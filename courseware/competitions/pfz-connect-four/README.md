# pfz-connect-four

Connect Four tournament of module 12 of the course *Python from Zero*
(`content/python-from-zero/`, module `pfz-12-project-connect-four`), to be
created on prod ML-Arena as a copy of challenge 65 (PettingZoo · Connect-Four,
flex_v1, `pettingzoo` env image, ELO-ranked), like `pym-puissance-4`
(challenge 198) for the French course. Not created yet: there is no
`state.json`, and the lessons link to `/challenges/connect-four-python-from-zero`,
the slug the name should give (to be confirmed once created).

| File | Role |
| --- | --- |
| `create.py` | Idempotent create / verify / benchmark / start / publish script |
| `state.json` | Written by `create.py`: the created challenge id and slug (absent until the first run) |
| `source_snapshot.json` | Challenge 65 as read for challenge 198 (`create.py` rewrites it) |
| `overview.md` | English overview page (`__CHALLENGE_ID__` is filled by `create.py`) |
| `agent_template.py` | English agent template handed to participants |
| `benchmark_agent.py` | Benchmark agent: win now, else block, else centre, else random legal (same code as 198's) |

Run with the SDK of the platform checkout (`benchmark_status` returns
`{"run", "checks"}`, SDK 4.3.0 and later):

```bash
PYTHONPATH=<path to mlarena-sdk> python create.py
```

Keys come from `courseware/.env`: `MLARENA_CREATOR_API_KEY` (creator routes) and
`MLARENA_STUDENT_API_KEY` (read-only visibility check). Attaching the challenge to
the course is done separately with the teacher key.
