#!/usr/bin/env python3
"""Self-test exercise_v1 packages locally, the way the ExercisePod does at load.

For each `competitions/<pkg>/` whose config.py says `kernel_version: exercise_v1`:

0. The backend's structural check of env.py (`_env_validation.validate_env_file`,
   the one the start gate applies), loaded by path from the platform checkout.
1. `exercisekit.env_loader.load_env` on the package directory, against a real
   runner zygote: env.py fits the contract, every `solution` passes and every
   `wrong` fails with a student verdict. This is the gate the pod applies before
   the challenge can start (`env_status=error` otherwise).
2. The lessons of the package's course embed every exercise key exactly once,
   with the directive ```` ```mlarena:exercise id={{<pkg>}} key=<key> ````, and
   embed no key the env does not declare. The publisher replaces `{{<pkg>}}`
   by the challenge id from `competitions/.mlarena-state.json`.
3. The scored points are reachable: the scored keys (points > 0) are embedded
   in the module's `kind: exercise` lesson.

The kit and the runner come from the platform checkout (`workers/exercise_v1`),
so this runs the code the pod runs. From the courseware directory:

    make exercise-selftest COURSE=python-from-zero            # every package
    make exercise-selftest COURSE=python-from-zero ONLY=pfz-01-first-steps
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
COURSEWARE = HERE.parent
PACKAGES_DIR = COURSEWARE / "competitions"
PLATFORM = Path(os.environ.get("MLARENA_PLATFORM_PATH", COURSEWARE.parents[2]))
sys.path[:0] = [str(PLATFORM / "workers"), str(PLATFORM / "workers" / "exercise_v1")]

from exercisekit.env_loader import load_env  # noqa: E402
from exercisekit.runner_client import RunnerClient  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_env_validation", PLATFORM / "backend/app/views/creator_challenge/_env_validation.py")
_env_validation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_env_validation)

DIRECTIVE = re.compile(r"^```mlarena:exercise id=\{\{([a-z0-9-]+)\}\} key=(\S+)\s*$", re.M)
RUNNER_START_TIMEOUT_SEC = 120

_LAUNCHER = """
from exercise_v1.runner.__main__ import preimport
preimport()
from exercise_v1.runner.zygote import Zygote
Zygote({sock!r}, allow_same_uid=True).serve_forever()
"""


def load_config(pkg: str) -> dict:
    spec = importlib.util.spec_from_file_location(f"cfg_{pkg}", PACKAGES_DIR / pkg / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CONFIG


def course_lessons(course: str) -> list[tuple[str, str, str, str]]:
    """(module slug, lesson slug, kind, text) for every lesson of the course."""
    base = COURSEWARE / "content" / course
    manifest = yaml.safe_load((base / "course.yaml").read_text(encoding="utf-8"))
    out = []
    for module in manifest["modules"]:
        for lesson in module["lessons"]:
            text = (base / lesson["file"]).read_text(encoding="utf-8")
            out.append((module["slug"], lesson["slug"], lesson.get("kind", "lesson"), text))
    return out


def start_runner(sock_dir: str):
    sock = os.path.join(sock_dir, "runner.sock")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg",
           "HOME": tempfile.gettempdir(),
           "PYTHONPATH": os.pathsep.join(sys.path[:2])}
    proc = subprocess.Popen([sys.executable, "-c", _LAUNCHER.format(sock=sock)], env=env)
    deadline = time.monotonic() + RUNNER_START_TIMEOUT_SEC
    while not os.path.exists(sock):
        if proc.poll() is not None:
            raise SystemExit(f"the runner exited with {proc.returncode}")
        if time.monotonic() > deadline:
            proc.kill()
            raise SystemExit(f"the runner did not listen within {RUNNER_START_TIMEOUT_SEC}s")
        time.sleep(0.05)
    return proc, RunnerClient(sock)


def check_package(pkg: str, cfg: dict, runner: RunnerClient, lessons) -> list[str]:
    errors: list[str] = []
    structural = _env_validation.validate_env_file(
        "exercise_v1", (PACKAGES_DIR / pkg / "env.py").read_text(encoding="utf-8"))
    errors += [f"{pkg}: env.py line {e['line']}: {e['msg']} (the backend refuses to start it)"
               for e in structural["errors"]]
    cwd = os.getcwd()
    try:
        loaded = load_env(str(PACKAGES_DIR / pkg), runner)
    except Exception as exc:                       # the report names the exercise
        return [f"{pkg}: load/self-test failed: {type(exc).__name__}: {exc}"]
    finally:
        os.chdir(cwd)
    exercises = loaded.exercises
    for ex in exercises.values():
        if ex.kind == "code" and not ex.wrong:
            errors.append(f"{pkg}/{ex.key}: a code exercise needs at least one `wrong`")

    embedded: dict[str, list[str]] = {}
    for module_slug, lesson_slug, kind, text in lessons:
        for ref, key in DIRECTIVE.findall(text):
            if ref == pkg:
                embedded.setdefault(key, []).append(f"{module_slug}/{lesson_slug}")
    for key, where in embedded.items():
        if key not in exercises:
            errors.append(f"{pkg}: lesson(s) {where} embed key {key!r}, which env.py does not declare")
        elif len(where) > 1:
            errors.append(f"{pkg}/{key}: embedded {len(where)} times ({where})")
    for key in exercises:
        if key not in embedded:
            errors.append(f"{pkg}/{key}: not embedded in any lesson")

    module_slug = cfg["module_slug"]
    check_lessons = {f"{m}/{s}" for m, s, kind, _ in lessons if m == module_slug and kind == "exercise"}
    if not check_lessons:
        errors.append(f"{pkg}: module {module_slug!r} has no `kind: exercise` lesson")
    total = sum(ex.points for ex in exercises.values())
    if total == 0:
        errors.append(f"{pkg}: no scored exercise (every points=0)")
    for ex in exercises.values():
        where = embedded.get(ex.key, [])
        if ex.points > 0 and where and where[0] not in check_lessons:
            errors.append(f"{pkg}/{ex.key}: scored ({ex.points} pt) but embedded in {where[0]}, "
                          f"not in the check lesson")
    scored = sum(1 for ex in exercises.values() if ex.points > 0)
    practice = len(exercises) - scored
    print(f"  {pkg}: OK load + self-test — {scored} scored ({total} pts), {practice} practice"
          if not errors else f"  {pkg}: {len(errors)} problem(s)")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--course", required=True)
    ap.add_argument("--only", action="append", help="one package (repeatable)")
    args = ap.parse_args()

    pkgs = []
    for d in sorted(PACKAGES_DIR.iterdir()):
        if (d / "config.py").is_file() and (not args.only or d.name in args.only):
            cfg = load_config(d.name)
            if cfg.get("kernel_version") == "exercise_v1" and cfg.get("course") == args.course:
                pkgs.append((d.name, cfg))
    if args.only and len(pkgs) != len(args.only):
        found = {p for p, _ in pkgs}
        raise SystemExit(f"not exercise_v1 packages of {args.course}: {sorted(set(args.only) - found)}")
    if not pkgs:
        raise SystemExit(f"no exercise_v1 package declares course {args.course!r}")

    lessons = course_lessons(args.course)
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="exself-") as sock_dir:
        proc, runner = start_runner(sock_dir)
        try:
            for pkg, cfg in pkgs:
                errors += check_package(pkg, cfg, runner, lessons)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    # Every directive of the course names a known package.
    known = {p for p, _ in pkgs} if not args.only else None
    if known is not None:
        for module_slug, lesson_slug, _, text in lessons:
            for ref, key in DIRECTIVE.findall(text):
                if ref not in known:
                    errors.append(f"{module_slug}/{lesson_slug}: directive names unknown package {ref!r}")
    for e in errors:
        print("FAIL", e)
    print(f"{len(pkgs)} package(s), {len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
