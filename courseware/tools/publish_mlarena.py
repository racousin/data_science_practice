#!/usr/bin/env python3
"""Sync the Markdown courseware into an ML-Arena course.

``mlarena.author_course_from_dir`` is create-only: re-running it duplicates
every module and lesson. Teaching material is edited constantly, so this script
does an **idempotent sync** instead — create on first run, update in place after
— while staying a pure client-side composition of the public SDK methods (no
new endpoint, per the frontend↔SDK parity rule).

Identity is by slug, recorded in ``.mlarena-state.json`` next to ``course.yaml``:

    { "https://ml-arena.com": { "course_id": 31,
                                "modules": {"s1-git-and-packaging": 12},
                                "lessons": {"s1-git-and-packaging/why-git": 88} } }

Commit that file — it is what makes a second run an update rather than a
duplicate. If it is lost, the script re-resolves modules by slug from the server
and only the lesson→id map has to be rebuilt (also by slug).

Publishing overwrites the server, so it is guarded. Before it writes anything
it compares the live course against the **baseline** — what the server held
right after the last publish, recorded under ``"published"`` in the same state
file — and refuses if the two differ, because the difference is an edit someone
made in the ML-Arena editor that this run would destroy. ``--force`` overrides
it deliberately; ``lesson_sync.py`` explains why the comparison is three-way
and not simply repo-vs-live.

Token scopes (see mlarena-sdk/PROCESS.md):
  * creating the course itself works with **any** scope and flips the account to
    teacher;
  * authoring modules/lessons requires a **``mlk_teacher_…``** token.

Usage::

    export MLARENA_API_KEY=mlk_teacher_...
    python tools/publish_mlarena.py content/python-ai-engineering --dry-run
    python tools/publish_mlarena.py content/python-ai-engineering
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The guard. Imported here rather than duplicated so the publisher, the checker
# and the puller cannot disagree about what "unchanged" means.
import lesson_sync  # noqa: E402

STATE_FILENAME = ".mlarena-state.json"

# ![alt](path) where path is a local, relative file — remote URLs and already
# uploaded media URLs are left alone.
LOCAL_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((?!https?://|/)([^)\s]+)\)")

COURSE_META_FIELDS = {"name", "code", "description", "visibility",
                      "instructor_name", "start_date", "end_date"}
MODULE_META_FIELDS = {"title", "summary", "icon", "visibility"}


# --------------------------------------------------------------------------- #
# SDK loading
# --------------------------------------------------------------------------- #


def load_sdk(sdk_path: str | None):
    """Import `mlarena`, optionally from a local checkout.

    Fails loud with an actionable message rather than degrading to raw HTTP —
    the SDK is the contract with the backend, and hand-rolled requests would
    drift from it.
    """
    if sdk_path:
        resolved = os.path.abspath(os.path.expanduser(sdk_path))
        if not os.path.isdir(os.path.join(resolved, "mlarena")):
            raise SystemExit(f"--sdk-path {resolved!r} does not contain a 'mlarena' package")
        sys.path.insert(0, resolved)
    try:
        import mlarena
    except ImportError as exc:
        raise SystemExit(
            "the 'mlarena' SDK is not importable.\n"
            "  pip install -e ../../mlarena-sdk\n"
            "  or pass --sdk-path /path/to/mlarena-sdk"
        ) from exc
    return mlarena


# --------------------------------------------------------------------------- #
# Manifest + state
# --------------------------------------------------------------------------- #


def load_manifest(base: str) -> dict:
    for name in ("course.yaml", "course.yml", "course.json"):
        path = os.path.join(base, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                return json.load(fh) if name.endswith(".json") else yaml.safe_load(fh)
    raise SystemExit(f"no course.yaml in {base}")


def load_state(base: str, base_url: str) -> dict:
    path = os.path.join(base, STATE_FILENAME)
    if not os.path.isfile(path):
        return {"course_id": None, "modules": {}, "lessons": {},
                "published": lesson_sync.empty_snapshot()}
    with open(path, encoding="utf-8") as fh:
        all_state = json.load(fh)
    entry = all_state.get(base_url) or {}
    return {
        "course_id": entry.get("course_id"),
        "modules": entry.get("modules") or {},
        "lessons": entry.get("lessons") or {},
        # What the server held right after our last publish. The guard compares
        # the live course against this rather than against the repo, which is
        # the only way to tell an edit made here from one made on the website.
        "published": entry.get("published") or lesson_sync.empty_snapshot(),
    }


def save_state(base: str, base_url: str, state: dict) -> None:
    path = os.path.join(base, STATE_FILENAME)
    all_state = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            all_state = json.load(fh)
    all_state[base_url] = state
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(all_state, fh, indent=2, sort_keys=True)
        fh.write("\n")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# An in-lesson exercise names its exercise_v1 package, not a server id:
#     ```mlarena:exercise id={{pfz-01-first-steps}} key=c-to-f
# The id is the package's entry in competitions/.mlarena-state.json for the
# base URL (written by `build_competitions.py build`), so one lesson file
# publishes to any platform. `pull_mlarena.py` writes the reference back.
EXERCISE_REF_RE = re.compile(r"^(```mlarena:exercise id=)\{\{([a-z0-9-]+)\}\}", re.M)
EXERCISE_ID_RE = re.compile(r"^(```mlarena:exercise id=)(\d+)(?=\s)", re.M)
COMPETITIONS_STATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "competitions", ".mlarena-state.json")
_exercise_ids: dict[str, int] | None = None


def set_exercise_refs(base_url: str) -> dict[str, int]:
    """Load package -> challenge id for `base_url`. Called once by each entry
    point before any lesson body is read."""
    global _exercise_ids
    ids: dict[str, int] = {}
    if os.path.isfile(COMPETITIONS_STATE):
        with open(COMPETITIONS_STATE, encoding="utf-8") as fh:
            entry = json.load(fh).get(base_url) or {}
        ids = {pkg: c["id"] for pkg, c in (entry.get("competitions") or {}).items()}
    _exercise_ids = ids
    return ids


def builder_links(base_url: str) -> dict[str, set[int]]:
    """module slug -> the challenge ids `build_competitions.py attach` links to it
    on `base_url` (its packages' `module_slug`). Those links belong to the builder,
    not to course.yaml, so the drift check leaves them out unless course.yaml
    declares them as well."""
    if not os.path.isfile(COMPETITIONS_STATE):
        return {}
    with open(COMPETITIONS_STATE, encoding="utf-8") as fh:
        entry = json.load(fh).get(base_url) or {}
    owned: dict[str, set[int]] = {}
    for c in (entry.get("competitions") or {}).values():
        if c.get("module_slug"):
            owned.setdefault(c["module_slug"], set()).add(c["id"])
    return owned


def resolve_exercise_refs(body: str, where: str) -> str:
    if not EXERCISE_REF_RE.search(body):
        return body
    if _exercise_ids is None:
        raise RuntimeError("set_exercise_refs(base_url) was not called")

    def sub(match: re.Match) -> str:
        pkg = match.group(2)
        if pkg not in _exercise_ids:
            raise SystemExit(f"{where}: exercise package {pkg!r} has no challenge id for this "
                             f"platform — run `build_competitions.py build --course <course> "
                             f"--only {pkg}` first")
        return f"{match.group(1)}{_exercise_ids[pkg]}"
    return EXERCISE_REF_RE.sub(sub, body)


def unresolve_exercise_refs(body: str) -> str:
    """The inverse, for a body read from the server."""
    if _exercise_ids is None:
        raise RuntimeError("set_exercise_refs(base_url) was not called")
    by_id = {cid: pkg for pkg, cid in _exercise_ids.items()}
    return EXERCISE_ID_RE.sub(
        lambda m: f"{m.group(1)}{{{{{by_id[int(m.group(2))]}}}}}" if int(m.group(2)) in by_id
        else m.group(0), body)


def read_body(base: str, lesson: dict) -> str:
    if lesson.get("file"):
        path = os.path.join(base, lesson["file"])
        if not os.path.isfile(path):
            raise SystemExit(f"lesson file not found: {path}")
        with open(path, encoding="utf-8") as fh:
            return resolve_exercise_refs(fh.read(), path)
    if "body_md" in lesson:
        return resolve_exercise_refs(lesson["body_md"], lesson.get("title", "body_md"))
    raise SystemExit(f"lesson {lesson.get('title')!r} has neither 'file' nor 'body_md'")


def meta(spec: dict, allowed: set) -> dict:
    return {k: v for k, v in spec.items() if k in allowed and v is not None}


# --------------------------------------------------------------------------- #
# The guard
# --------------------------------------------------------------------------- #


def build_plan(base: str, course_spec: dict, modules: list, publish_all: bool,
               full_run: bool) -> dict:
    """What this run would write, in the shape `lesson_sync` compares.

    Only fields the publisher actually sends are included, because a field it
    does not send is one it cannot destroy: `kind` (set at creation, never
    updated) and a module's `visibility` (written as `visibility`, read back as
    `is_published`, so the two are not comparable) are both absent by design.
    """
    plan = lesson_sync.empty_snapshot()
    plan["course"] = meta(course_spec, COURSE_META_FIELDS)
    # reorder_modules takes the course's whole module list, so a --module run
    # does not touch the order and must not claim to.
    if full_run:
        plan["module_order"] = [m.get("slug") or slugify(m["title"]) for m in modules]

    for spec in modules:
        mslug = spec.get("slug") or slugify(spec["title"])
        entry = meta(spec, MODULE_META_FIELDS)
        entry.pop("visibility", None)
        lessons = spec.get("lessons") or []
        entry["lessons"] = [l.get("slug") or slugify(l["title"]) for l in lessons]
        plan["modules"][mslug] = entry

        for lesson in lessons:
            lslug = lesson.get("slug") or slugify(lesson["title"])
            item = {
                "title": lesson["title"],
                "gated": bool(lesson.get("gated", False)),
                "is_published": bool(lesson.get("is_published", False) or publish_all),
                "body": lesson_sync.digest(read_body(base, lesson)),
            }
            if lesson.get("estimated_minutes") is not None:
                item["estimated_minutes"] = lesson["estimated_minutes"]
            plan["lessons"][f"{mslug}/{lslug}"] = item
    return plan


def preflight(client, course_slug: str, plan: dict, baseline: dict,
              known_ids: dict, force: bool) -> list:
    """Everything on the website this run would overwrite and did not write.

    Costs one request plus one per lesson already live — the same order as
    `make check-sync`, a few seconds for a whole course, against a publish that
    is about to make as many writes.
    """
    try:
        course = client.course(course_slug)
    except Exception as exc:  # noqa: BLE001 — any failure here is the same failure
        note = f"cannot read the live course {course_slug!r} to check it first: {exc}"
        if force:
            print(f"warning: {note}\n         FORCE=1: publishing over it unchecked.",
                  file=sys.stderr)
            return []
        raise SystemExit(
            f"{note}\n"
            "Refusing to overwrite a course this run could not read. Fix the key,\n"
            "the base URL or the slug — or re-run with FORCE=1 to publish anyway.")

    ids = {f"{m['slug']}/{lesson['slug']}": lesson["id"]
           for m in course.get("modules") or []
           for lesson in m.get("lessons") or []}
    live_keys = [key for key in plan["lessons"] if key in ids]
    print(f"  checking {len(live_keys)} live lesson(s) against the last publish")

    bodies = {}
    for key in live_keys:
        row = client.get_lesson(ids[key])
        bodies[key] = row.get("lesson", row).get("body_md") or ""
    return lesson_sync.drift(baseline, lesson_sync.live_snapshot(course, bodies),
                             plan, known_ids)


# --------------------------------------------------------------------------- #
# Sync
# --------------------------------------------------------------------------- #


class Syncer:
    def __init__(self, client, base: str, state: dict, dry_run: bool, publish: bool,
                 skip_media: bool = False, plan: dict | None = None):
        self.c = client
        self.base = base
        self.state = state
        self.dry_run = dry_run
        self.publish = publish
        self.skip_media = skip_media
        self.plan = plan or lesson_sync.empty_snapshot()
        self.skipped_media: list[str] = []
        self.actions: list[str] = []
        # Every body written this run, so the baseline can record what the
        # server was left holding.
        self.sent_bodies: dict[str, str] = {}

    def log(self, verb: str, what: str) -> None:
        prefix = "would " if self.dry_run else ""
        line = f"  {prefix}{verb:<7} {what}"
        self.actions.append(line)
        print(line)

    # -- course ------------------------------------------------------------ #
    def sync_course(self, spec: dict) -> int:
        course_id = spec.get("course_id") or self.state.get("course_id")
        fields = meta(spec, COURSE_META_FIELDS)

        if course_id:
            self.log("update", f"course #{course_id} ({fields.get('name')})")
            if not self.dry_run:
                self.c.update_course(course_id, **fields)
            return course_id

        self.log("create", f"course {fields.get('name')!r}")
        if self.dry_run:
            return -1
        created = self.c.create_course(
            name=spec["name"],
            code=spec.get("code"),
            start_date=spec.get("start_date"),
            end_date=spec.get("end_date"),
            instructor_name=spec.get("instructor_name"),
            slug=spec.get("slug"),
            description=spec.get("description"),
            visibility=spec.get("visibility"),
        )
        print(f"    enrollment_link: {created.get('enrollment_link')}")
        print(f"    join_code:       {created.get('join_code')}")
        return created["id"]

    # -- modules ----------------------------------------------------------- #
    def resolve_module(self, spec: dict) -> tuple[int, dict | None]:
        """Return (module_id, server_detail). Creates the module if unknown."""
        slug = spec.get("slug") or slugify(spec["title"])
        module_id = spec.get("module_id") or self.state["modules"].get(slug)

        if module_id is None and not self.dry_run:
            # State file lost or first run: look the slug up on the server
            # before creating, so a re-run never duplicates.
            for m in self.c.list_modules():
                if m.get("slug") == slug:
                    module_id = m["id"]
                    break

        if module_id is None:
            self.log("create", f"module {slug}")
            if self.dry_run:
                return -1, None
            created = self.c.create_module(
                title=spec["title"], slug=slug, summary=spec.get("summary"),
                icon=spec.get("icon"), visibility=spec.get("visibility", "private"),
            )
            module_id = created["id"]
            self.state["modules"][slug] = module_id
            return module_id, created

        self.log("update", f"module {slug} (#{module_id})")
        self.state["modules"][slug] = module_id
        if self.dry_run:
            return module_id, None
        fields = meta(spec, MODULE_META_FIELDS)
        if fields:
            self.c.update_module(module_id, **fields)
        return module_id, self.c.get_module(module_id)

    # -- lessons ----------------------------------------------------------- #
    def sync_lessons(self, module_id: int, module_slug: str, detail: dict | None,
                     specs: list) -> None:
        existing = {}
        if detail:
            for lsn in detail.get("lessons") or []:
                existing[lsn["slug"]] = lsn["id"]

        ordered: list[int] = []
        for spec in specs:
            slug = spec.get("slug") or slugify(spec["title"])
            key = f"{module_slug}/{slug}"
            body = read_body(self.base, spec)
            # The live module is authoritative when we have it: a lesson
            # deleted in the course editor is gone from `existing` while the
            # lockfile still holds its dead id, and taking that id sends every
            # later call to a lesson the server no longer has ("Lesson not
            # found or not owned", mid-run). Falling back to the lockfile is
            # for the dry run, where `detail` is None and nothing is written.
            if detail is not None:
                lesson_id = existing.get(slug)
            else:
                lesson_id = self.state["lessons"].get(key)

            if lesson_id is None:
                self.log("create", f"lesson {key} ({len(body)} chars)")
                if self.dry_run:
                    self.upload_media(-1, body)
                    continue
                lesson = self.c.create_lesson(
                    module_id, title=spec["title"], kind=spec.get("kind", "lesson"),
                    slug=slug, body_md=body, gated=bool(spec.get("gated", False)),
                )
                lesson_id = lesson["id"]
                self.state["lessons"][key] = lesson_id
            else:
                self.log("update", f"lesson {key} ({len(body)} chars)")
                if self.dry_run:
                    self.upload_media(-1, body)
                    continue

            # Media upload needs the lesson id, so the body is written only once
            # the local image paths have been rewritten to served URLs.
            body = self.upload_media(lesson_id, body)

            updates: dict = {
                "title": spec["title"],
                "body_md": body,
                "gated": bool(spec.get("gated", False)),
            }
            if spec.get("estimated_minutes") is not None:
                updates["estimated_minutes"] = spec["estimated_minutes"]
            updates["is_published"] = bool(spec.get("is_published", False) or self.publish)
            self.c.update_lesson(lesson_id, **updates)

            self.state["lessons"][key] = lesson_id
            self.record(key, body)
            ordered.append(lesson_id)

        if len(ordered) > 1 and not self.dry_run:
            self.c.reorder_lessons(module_id, ordered)

    def record(self, key: str, body: str) -> None:
        """Baseline this lesson the moment the server takes it.

        Written per lesson rather than once at the end so that a run which dies
        half way still leaves an honest record: without it the lessons already
        written would look, to the next run, like edits someone else made.
        """
        self.sent_bodies[key] = body
        entry = dict(self.plan["lessons"].get(key) or {})
        entry["body"] = lesson_sync.digest(body)
        self.state["published"]["lessons"][key] = entry

    # -- media ------------------------------------------------------------- #
    def upload_media(self, lesson_id: int, body: str) -> str:
        """Upload every locally-referenced image and rewrite the body to the
        served URLs.

        Markdown keeps repo-relative paths (so the PPTX build and a local
        preview both work); ML-Arena needs its own URLs. Rewriting happens here
        rather than in the source files so the two outputs stay in sync.
        """
        replacements: dict[str, str] = {}
        for _alt, rel in LOCAL_IMAGE_RE.findall(body):
            if rel in replacements:
                continue
            path = os.path.join(self.base, rel)
            if not os.path.isfile(path):
                raise SystemExit(
                    f"lesson image not found: {path}\n"
                    f"  referenced as ![...]({rel})"
                )
            if self.dry_run:
                replacements[rel] = rel
                self.log("upload", f"media {rel}")
                continue
            if self.skip_media:
                # Leave the relative path in the body untouched: it renders as a
                # broken image for now, but a re-run once the server-side upload
                # works will find it and rewrite it. Rewriting to a placeholder
                # would make the reference unrecoverable.
                self.skipped_media.append(rel)
                self.log("skip", f"media {rel}")
                continue
            result = self.c.upload_lesson_media(lesson_id, path)
            replacements[rel] = result["url"]

        for rel, url in replacements.items():
            body = body.replace(f"]({rel})", f"]({url})")
        return body

    # -- competitions ------------------------------------------------------ #
    def sync_competitions(self, module_id: int, detail: dict | None, specs: list) -> None:
        # `get_module` lists a module's links under `challenges` since the
        # platform's challenge rename. Reading the old `competitions` key found
        # none, so every run re-attached every declared challenge — a 409 on
        # one already attached, and a silent re-attach of one detached on the
        # website.
        attached = set()
        if detail:
            attached = {c["challenge"]["id"] for c in detail["challenges"]}
        for comp in specs:
            cid = comp["competition_id"]
            if cid in attached:
                continue
            self.log("attach", f"challenge #{cid} -> module #{module_id}")
            if not self.dry_run:
                self.c.attach_challenge(module_id, cid, label=comp.get("label"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("course_dir", help="directory containing course.yaml")
    ap.add_argument("--base-url", default=os.environ.get("MLARENA_BASE_URL",
                                                         "https://ml-arena.com"))
    ap.add_argument("--api-key", default=os.environ.get("MLARENA_API_KEY"),
                    help="defaults to $MLARENA_API_KEY")
    ap.add_argument("--sdk-path", default=os.environ.get("MLARENA_SDK_PATH"),
                    help="local mlarena-sdk checkout to import from")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan without touching the server")
    ap.add_argument("--publish", action="store_true",
                    help="force is_published=True on every lesson")
    ap.add_argument("--module", action="append",
                    help="sync only this module slug (repeatable)")
    ap.add_argument("--skip-media", action="store_true",
                    help="publish lesson text without uploading images. The "
                         "relative paths stay in the body, so a later run "
                         "uploads and rewrites them.")
    ap.add_argument("--force", action="store_true",
                    help="publish over a website edit this repo has not seen. "
                         "Read it first: `make check-sync DIFF=1`.")
    args = ap.parse_args()

    if not args.api_key and not args.dry_run:
        raise SystemExit("no API key: set $MLARENA_API_KEY or pass --api-key")

    scope = args.api_key.split("_")[1] if args.api_key and args.api_key.count("_") >= 3 else None
    if scope and scope != "teacher":
        print(
            f"warning: token scope is '{scope}'. Creating the course works with any\n"
            f"         scope, but authoring modules/lessons requires a 'mlk_teacher_…'\n"
            f"         token (mint one on your ML-Arena Profile page). Expect a 403\n"
            f"         on the first /api/teacher/* call.",
            file=sys.stderr,
        )

    base = os.path.abspath(args.course_dir)
    set_exercise_refs(args.base_url)
    manifest = load_manifest(base)
    course_spec = dict(manifest.get("course") or {})
    modules = manifest.get("modules") or []
    if args.module:
        wanted = set(args.module)
        modules = [m for m in modules
                   if (m.get("slug") or slugify(m["title"])) in wanted]
        if not modules:
            raise SystemExit(f"no module matched {sorted(wanted)}")

    state = load_state(base, args.base_url)
    # The guard reads the live course by slug. A manifest without one can still
    # be published — it just cannot be checked, and says so rather than dying
    # on a KeyError deep in the run.
    course_slug = course_spec.get("slug")
    full_run = not args.module
    scope = None if full_run else [m.get("slug") or slugify(m["title"]) for m in modules]
    plan = build_plan(base, course_spec, modules, args.publish, full_run)

    # A dry run reads the live course too, when it has a key: "what would this
    # overwrite?" is the question it is asked, and the plan alone cannot answer
    # it. It still writes nothing, here or on the server.
    client = None
    if not args.dry_run or args.api_key:
        mlarena = load_sdk(args.sdk_path)
        client = mlarena.connect(api_key=args.api_key, base_url=args.base_url)

    print(f"ML-Arena sync -> {args.base_url}")

    # Nothing to protect until the course exists.
    found: list = []
    live_course = state.get("course_id") or course_spec.get("course_id")
    if client is not None and course_slug and live_course:
        found = preflight(client, course_slug, plan, state["published"],
                          state["lessons"], args.force)
        if found:
            # stdout, like check_sync's findings: this is the run's output, and
            # a refusal interleaved with the plan on stderr reads as neither.
            print(lesson_sync.report(found))
            if args.dry_run:
                print("\n(dry run — nothing was written)")
                return 1
            if not args.force:
                return 1
            print("\nFORCE=1 — overwriting all of the above.\n")
        else:
            print("  in sync with the last publish — nothing on the website to lose")
    elif client is None:
        print("  drift check skipped: no API key, so the live course was not read")
    elif live_course and not course_slug:
        print("  drift check skipped: course.yaml declares no slug, so the live "
              "course cannot be read back. This run is unguarded.")

    syncer = Syncer(client, base, state, args.dry_run, args.publish,
                    skip_media=args.skip_media, plan=plan)

    def checkpoint() -> None:
        """Persist the id map so a failure part-way never orphans what was
        already created — re-running must update, not duplicate."""
        if not args.dry_run:
            save_state(base, args.base_url, state)

    try:
        course_id = syncer.sync_course(course_spec)
        if course_id > 0:
            state["course_id"] = course_id
        checkpoint()

        cover = course_spec.get("cover")
        if cover and not args.dry_run:
            syncer.log("upload", f"cover {cover}")
            client.set_course_cover(course_id, os.path.join(base, cover))

        # Which modules the course already carries. link_module rejects a
        # duplicate link with an error, so a second run would die on the first
        # module without this — breaking the idempotency this script exists to
        # provide. Checking beforehand is preferable to catching the error,
        # which would also swallow genuine link failures.
        already_linked: set[int] = set()
        if not args.dry_run:
            # Each row is a course-module link: `id` is the link's id,
            # `module_id` the module's.
            already_linked = {m["module_id"]
                              for m in client.list_course_modules(course_id)}

        ordered_modules: list[int] = []
        for position, spec in enumerate(modules):
            module_slug = spec.get("slug") or slugify(spec["title"])
            module_id, detail = syncer.resolve_module(spec)
            checkpoint()
            syncer.sync_lessons(module_id, module_slug, detail,
                                spec.get("lessons") or [])
            syncer.sync_competitions(module_id, detail,
                                     spec.get("competitions") or [])
            checkpoint()

            if not args.dry_run:
                if module_id not in already_linked:
                    syncer.log("link", f"module {module_slug} -> course #{course_id}")
                    client.link_module(course_id, module_id, position=position)
                ordered_modules.append(module_id)

        # reorder_modules takes the course's complete module list — it is a
        # reorder, not a partial move — so a --module run has nothing to say
        # about order and must not try. The manifest's order is authoritative
        # only when the whole manifest was synced.
        if args.module:
            syncer.log("skip", "reorder (only part of the course was synced)")
        elif len(ordered_modules) > 1:
            client.reorder_modules(course_id, ordered_modules)
    except Exception as exc:
        checkpoint()
        print(f"\nsync stopped: {exc}", file=sys.stderr)
        if not args.dry_run:
            print(f"state saved to {os.path.join(base, STATE_FILENAME)} — "
                  f"re-running resumes rather than duplicating.", file=sys.stderr)
        raise

    if not args.dry_run:
        # The baseline for the next run. Metadata comes from re-reading the
        # server (a field it renames or normalises on the way in would
        # otherwise read as drift for ever after); bodies come from what was
        # sent, since they were not read back.
        try:
            after = client.course(course_slug) if course_slug else None
        except Exception as exc:  # noqa: BLE001
            print(f"\nwarning: published, but the course could not be re-read to record\n"
                  f"         the baseline ({exc}). Lesson bodies are recorded; the next\n"
                  f"         run falls back to comparing metadata against the repo.",
                  file=sys.stderr)
        else:
            if after is not None:
                state["published"] = lesson_sync.absorb(
                    state["published"],
                    lesson_sync.live_snapshot(after, syncer.sent_bodies),
                    modules=scope, course_meta=True, module_order=full_run)
        checkpoint()
        print(f"\nstate written to {os.path.join(base, STATE_FILENAME)} — commit it.")
        print(f"course: {args.base_url}/courses/{course_spec.get('slug')}")
        if syncer.skipped_media:
            unique = sorted(set(syncer.skipped_media))
            print(f"\n{len(unique)} image(s) NOT uploaded (--skip-media):")
            for rel in unique:
                print(f"  {rel}")
            print("Their markdown references are unchanged, so re-running "
                  "without --skip-media will upload and rewrite them.")
    else:
        print(f"\n{len(syncer.actions)} action(s) planned. Re-run without --dry-run to apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
