# Courseware build — Markdown source of truth -> PPTX decks + ML-Arena course.
#
# Dependencies are pulled per-invocation by `uv run --with`, so there is no
# environment to create or keep in sync.

# Keys live in `.env` next to this file (gitignored — it is a secret), one
# `NAME=value` per line, so no target needs them exported by hand:
#
#   MLARENA_API_KEY=mlk_teacher_...          publish / check-sync / pull
#   MLARENA_TEACHER_API_KEY=mlk_teacher_...  competitions-attach
#   MLARENA_CREATOR_API_KEY=mlk_creator_...  competitions
#   MLARENA_STUDENT_API_KEY=mlk_user_...     tools/student_walk.py
#
# A key already exported in the shell wins, so a one-off run can still say
# `MLARENA_API_KEY=... make publish`.
-include .env
export MLARENA_API_KEY MLARENA_TEACHER_API_KEY MLARENA_CREATOR_API_KEY
export MLARENA_STUDENT_API_KEY

COURSE      ?= python-ai-engineering
CONTENT     := content/$(COURSE)
OUT         := build
BASE_URL    ?= https://ml-arena.com
# NO_MEDIA=1 publishes lesson text only (see publish_mlarena.py --skip-media).
NO_MEDIA    ?=
SDK_PATH    ?= ../../../mlarena-sdk

PY_SLIDES   := uv run --quiet --with python-pptx --with pyyaml --with matplotlib python
PY_PUBLISH  := uv run --quiet --with pyyaml --with requests python

.PHONY: exercise-selftest help slides check-slides check-sync pdf publish publish-dry pull pull-dry pull-all \
        harvest clean test-tools \
        competitions competitions-status competitions-publish competitions-attach

help:
	@echo "make slides       — build one PPTX per session into $(OUT)/slides"
	@echo "make check-slides — list slides whose content overflows the slide"
	@echo "make pdf          — slides, then convert to PDF (needs LibreOffice)"
	@echo "make pull-all     — make the repo match the website, every course, then"
	@echo "                    verify (website is the truth; commit and push after)"
	@echo "make check-sync   — has anyone edited the course on the website?"
	@echo "make pull-dry     — show what a pull would change here (DIFF=1: the text)"
	@echo "make pull         — rewrite the Markdown and course.yaml from the website"
	@echo "make publish-dry  — show what would change on $(BASE_URL), and what"
	@echo "                    publishing would overwrite there"
	@echo "make publish      — sync content to ML-Arena (needs MLARENA_API_KEY)"
	@echo "                    refuses if the website has been edited since the"
	@echo "                    last publish; FORCE=1 overwrites it anyway"
	@echo "                    add NO_MEDIA=1 to publish text without images"
	@echo "                    add MODULE=<slug> to publish one session"
	@echo "make harvest      — re-extract Markdown from the React site into _harvest/"
	@echo "make clean        — remove $(OUT)/"
	@echo
	@echo "make competitions          — build/benchmark/start the session competitions"
	@echo "make competitions-overview — re-publish overview.md alone (works on a"
	@echo "                             started competition; ONLY=<pkg> for one)"
	@echo "make competitions-status   — show what is live"
	@echo "make competitions-publish  — flip them public"
	@echo "make competitions-attach   — link them to their modules (TEACHER key)"
	@echo
	@echo "Variables: COURSE=$(COURSE)  BASE_URL=$(BASE_URL)"

# --------------------------------------------------------------------------- #
# Slides
# --------------------------------------------------------------------------- #

slides:
	$(PY_SLIDES) tools/build_slides.py $(CONTENT) --out $(OUT)/slides --strict-assets

# Slides whose content renders off the bottom. The deck builder shrinks the font
# until the content fits and then gives up silently, so this is the only way to
# see it without reading 300 slides. Exits non-zero, so it gates a build.
check-slides:
	$(PY_SLIDES) tools/check_slide_overflow.py $(CONTENT) $(if $(MODULE),--module $(MODULE)) $(if $(VERBOSE),--verbose)

# One session only:  make slides-one MODULE=s2-agentic-coding
slides-one:
	$(PY_SLIDES) tools/build_slides.py $(CONTENT) --out $(OUT)/slides \
		--module $(MODULE) --strict-assets

SOFFICE := /Applications/LibreOffice.app/Contents/MacOS/soffice

pdf: slides
	@test -x $(SOFFICE) || { echo "LibreOffice not found at $(SOFFICE)"; exit 1; }
	@mkdir -p $(OUT)/pdf
	$(SOFFICE) --headless --convert-to pdf --outdir $(OUT)/pdf $(OUT)/slides/*.pptx
	@echo "PDFs in $(OUT)/pdf"

# --------------------------------------------------------------------------- #
# ML-Arena
# --------------------------------------------------------------------------- #

# Read-only. Publishing is one-way (it overwrites body_md), so an edit made in
# the ML-Arena course editor is destroyed by the next `make publish` with no
# warning. This is what tells you before that happens.
check-sync:
	@test -n "$$MLARENA_API_KEY" || { \
		echo "MLARENA_API_KEY is not set (needs a mlk_teacher_... key)."; exit 1; }
	$(PY_PUBLISH) tools/check_sync.py $(CONTENT) --base-url $(BASE_URL) \
		$(if $(MODULE),--module $(MODULE)) $(if $(QUICK),--quick) $(if $(DIFF),--diff)

# The other direction, and the answer to what check-sync finds: make the repo
# match the website, so a website edit survives the next publish. Lesson bodies,
# images uploaded in the editor, and everything course.yaml declares, edited a
# line at a time so its comments survive; a module added, removed or reordered
# on the website is reported, not made. See tools/pull_mlarena.py.
pull-dry:
	@test -n "$$MLARENA_API_KEY" || { \
		echo "MLARENA_API_KEY is not set (needs a mlk_teacher_... key)."; exit 1; }
	$(PY_PUBLISH) tools/pull_mlarena.py $(CONTENT) --base-url $(BASE_URL) \
		$(if $(MODULE),--module $(MODULE)) --dry-run $(if $(DIFF),--diff)

pull:
	@test -n "$$MLARENA_API_KEY" || { \
		echo "MLARENA_API_KEY is not set (needs a mlk_teacher_... key)."; exit 1; }
	$(PY_PUBLISH) tools/pull_mlarena.py $(CONTENT) --base-url $(BASE_URL) \
		$(if $(MODULE),--module $(MODULE)) $(if $(DIFF),--diff)

# The whole round trip, website -> repo, for every course under content/: pull
# each one, then check-sync each one, which fails if anything is still apart
# (only a module-level restructure can be). What is left is git:
#   git add -A content && git commit -m "Pull the website" && git push
COURSES := $(patsubst content/%/course.yaml,%,$(wildcard content/*/course.yaml))

pull-all:
	@test -n "$$MLARENA_API_KEY" || { \
		echo "MLARENA_API_KEY is not set (needs a mlk_teacher_... key)."; exit 1; }
	@set -e; for c in $(COURSES); do \
		echo "== pull $$c"; \
		$(PY_PUBLISH) tools/pull_mlarena.py content/$$c --base-url $(BASE_URL); \
	done; \
	for c in $(COURSES); do \
		echo "== check-sync $$c"; \
		$(PY_PUBLISH) tools/check_sync.py content/$$c --base-url $(BASE_URL); \
	done
	@git status --short -- content

# Both targets read the live course before they plan anything: publishing
# overwrites it, so the run refuses unless the server still holds what this repo
# last put there (tools/lesson_sync.py). That check is inside the publisher, not
# in front of it — remembering to run `make check-sync` first is exactly what
# failed once already, and cost a lesson title.
publish-dry:
	$(PY_PUBLISH) tools/publish_mlarena.py $(CONTENT) \
		--base-url $(BASE_URL) --sdk-path $(SDK_PATH) --dry-run \
		$(if $(MODULE),--module $(MODULE))

publish:
	@test -n "$$MLARENA_API_KEY" || { \
		echo "MLARENA_API_KEY is not set."; \
		echo "Mint a teacher-scope key (mlk_teacher_...) on your ML-Arena Profile page,"; \
		echo "then put it in courseware/.env as MLARENA_API_KEY=mlk_teacher_..."; \
		exit 1; }
	$(PY_PUBLISH) tools/publish_mlarena.py $(CONTENT) \
		--base-url $(BASE_URL) --sdk-path $(SDK_PATH) $(if $(NO_MEDIA),--skip-media) \
		$(if $(MODULE),--module $(MODULE)) $(if $(FORCE),--force)

# --------------------------------------------------------------------------- #
# Competitions
#
# One per taught session; see competitions/README.md. `build` refuses to start a
# competition whose reference solution does not score its declared benchmark, so
# a green run is evidence the scoring works end to end.
# --------------------------------------------------------------------------- #

PY_COMPS := uv run --quiet --with requests python
COMP_ARGS := --base-url $(BASE_URL) --course $(COURSE)

# API-key auth matches the scope exactly, and these are /api/creator_competition/*
# routes: a teacher key is rejected. MLARENA_API_KEY is a teacher key for every
# other target here, so the creator key is named separately and passed in — an
# unset one falls back to whatever is exported, which is the old behaviour.
CREATOR_KEY := $(if $(MLARENA_CREATOR_API_KEY),$(MLARENA_CREATOR_API_KEY),$(MLARENA_API_KEY))
COMP_ENV := MLARENA_SDK_PATH=$(SDK_PATH) MLARENA_API_KEY=$(CREATOR_KEY)

competitions:
	@test -n "$(CREATOR_KEY)" || { \
		echo "no creator key: set MLARENA_CREATOR_API_KEY=mlk_creator_... in courseware/.env"; \
		exit 1; }
	$(COMP_ENV) $(PY_COMPS) tools/build_competitions.py build $(COMP_ARGS) $(if $(ONLY),--only $(ONLY))

# The competition page is the one thing the platform does NOT lock at start, so
# a wording fix on a live challenge is this, not a `refresh` that would throw
# away the leaderboard.
competitions-overview:
	@test -n "$(CREATOR_KEY)" || { \
		echo "no creator key: set MLARENA_CREATOR_API_KEY=mlk_creator_... in courseware/.env"; \
		exit 1; }
	$(COMP_ENV) $(PY_COMPS) tools/build_competitions.py overview $(COMP_ARGS) $(if $(ONLY),--only $(ONLY))

competitions-status:
	$(COMP_ENV) $(PY_COMPS) tools/build_competitions.py status $(COMP_ARGS)

competitions-publish:
	$(COMP_ENV) $(PY_COMPS) tools/build_competitions.py publish $(COMP_ARGS)

# attach_competition is an /api/teacher/* route and API-key auth requires the
# scope to match exactly — a creator key is rejected here.
competitions-attach:
	@test -n "$$MLARENA_TEACHER_API_KEY" || { \
		echo "MLARENA_TEACHER_API_KEY is not set (needs a mlk_teacher_... key)."; exit 1; }
	MLARENA_SDK_PATH=$(SDK_PATH) $(PY_COMPS) tools/build_competitions.py attach $(COMP_ARGS)

# Every exercise_v1 package of COURSE through the real exercisekit + runner zygote
# (solution passes, every wrong fails), and its keys embedded once in the lessons.
#   make exercise-selftest COURSE=python-from-zero [ONLY=pfz-01-first-steps]
PY_EXERCISE := uv run --quiet --no-project --with pydantic --with requests --with numpy \
	--with 'pandas<3' --with matplotlib --with seaborn --with pyyaml python

exercise-selftest:
	$(PY_EXERCISE) tools/exercise_selftest.py --course $(COURSE) $(if $(ONLY),--only $(ONLY))

# The guard's and the competition builder's unit tests — no network. The
# builder's tests read the SDK checkout only to check its method signatures.
test-tools:
	MLARENA_SDK_PATH=$(SDK_PATH) uv run --quiet --with pytest --with requests --with pyyaml \
		pytest tools/test_lesson_sync.py tools/test_course_yaml.py \
		tools/test_build_competitions.py -q

# --------------------------------------------------------------------------- #
# Migration aid
# --------------------------------------------------------------------------- #

WEBSITE := ../website/src/pages

harvest:
	@for m in data-science-practice/module1 data-science-practice/module2 \
	          data-science-practice/module3 data-science-practice/module4 \
	          data-science-practice/module5 data-science-practice/module6 \
	          data-science-practice/module7 data-science-practice/module8 \
	          data-science-practice/module9 \
	          python-deep-learning/module1 python-deep-learning/module2 \
	          python-deep-learning/module3 python-deep-learning/module4; do \
		out="_harvest/$$(echo $$m | tr '/' '-')"; \
		[ -d "$(WEBSITE)/$$m" ] && python3 tools/harvest_website.py "$(WEBSITE)/$$m" --out "$$out" 2>/dev/null; \
	done
	@echo "harvested to _harvest/ (gitignored) — raw material, not deliverables"

clean:
	rm -rf $(OUT)
