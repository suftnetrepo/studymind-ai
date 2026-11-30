# GCSE learning pathway: runbook

GCSE (Mathematics 8300 and Chemistry 8462 first) reuses the existing accounts, modules, document upload and indexing, AI tutor,
quizzes, flashcards and summaries. It adds a feature flag, a student profile, two shared subject modules, automatic enrolment
and tooling to load content. It is **off by default** and must stay off in production until launch is approved.

## Switches

| Variable | Where | Meaning |
|---|---|---|
| `GCSE_ENABLED` | backend and web | `true` opens GCSE to everyone. Anything else (including unset) is closed. Both repos must have it on. |
| `GCSE_INTERNAL_EMAILS` | backend and web | Comma-separated accounts that may sign up and use GCSE while it is closed (internal testing). Keep the two lists the same. |

While closed: GCSE sign-up is refused (web and backend), GCSE modules disappear from lists and counts, and every module endpoint
(read, documents, outline, AI chat, quiz, flashcards, summary, enrol) answers 404 for everyone except the module owner, admins
and the internal allowlist. A GCSE student's account keeps working as an ordinary student account. Turning the flag back on
restores everything, because no data is changed.

`ENABLED_ROLES` is **not** changed by GCSE. GCSE sign-up is its own path (a student with `learning_profile=gcse`) and does not
open general student sign-up.

## How it is stored (no migration)

- GCSE student: `users.role = 'student'` and a server-managed `users.profile['gcse']` marker. `PATCH /api/auth/me` preserves it
  and ignores any client-supplied one. `/api/auth/learning-overview` returns `user.learning_profile` for GCSE students only
  (other accounts' payloads are unchanged).
- GCSE module: an ordinary class module whose `module_metadata['gcse']` holds `{board, subject, spec_code, tiers, published}`.
  Clients cannot write `module_metadata` except `emoji`, so a module cannot be made GCSE through the API.
- Enrolment: `ensure_gcse_enrolments` enrols a GCSE student in every **published**, active GCSE module at sign-up and on every
  sign-in. It is idempotent, never touches existing enrolments, and never blocks sign-up or sign-in. A student who leaves a
  subject is enrolled again at the next sign-in. Unpublish a module by setting `published` to `false`.

## Tutor safeguards (school-age users)

On GCSE modules only, the tutor prompt adds: age-appropriate tone for 14 to 16 year olds, stay on the subject and the student's
materials, decline unsuitable requests, never claim an official mark or grade, and signpost a trusted adult if a student seems
distressed. Every other prompt is unchanged. This is **not** a substitute for the legal and privacy review in the technical
assessment (UK GDPR and the Children's Code), which still gates public launch.

## Provisioning and content

Run against a **local or staging** database first. Both scripts are dry-run by default.

```
# 1. system lecturer + the two modules (idempotent)
python -m scripts.gcse.seed_gcse                                   # dry run: prints the database it would touch
GCSE_SYSTEM_PASSWORD='...' python -m scripts.gcse.seed_gcse --apply

# 2. discover and download permitted source material (outside any git repo)
python -m scripts.gcse.download_open_resources --root ~/dev/ciquis-gcse-materials --list
python -m scripts.gcse.download_open_resources --root ~/dev/ciquis-gcse-materials

# 3. ingest through the existing upload API
python -m scripts.gcse.ingest_gcse --content-dir ~/dev/ciquis-gcse-materials/gcse-content                      # dry run
GCSE_SYSTEM_PASSWORD='...' python -m scripts.gcse.ingest_gcse --content-dir ... --api-base http://127.0.0.1:8000 --apply
```

Rules the tooling enforces:
- Only files whose `permission_status` is `original`, `open_licence` or `permission_granted` are ingested. `unverified`,
  `pending_written_permission`, `restricted` and anything missing from the manifest are skipped.
- `download_open_resources` fetches only `open_licence` sources, honours `robots.txt`, rate limits, retries with backoff, validates
  PDFs and checks the Open Government Licence statement inside each document (first and last pages).
- **AQA is catalogued, never fetched.** AQA's terms allow personal or registered-centre use only, forbid reproduction without
  written permission, and forbid use in connection with AI tools. See the permission request draft in the materials folder.
- **Oak National Academy** is used through its official Open Curriculum API only (`OAK_API_KEY`, requested from Oak). The Oak
  website is not crawled (its robots.txt signals `ai-input=no`), and lessons Oak marks as restricted are skipped.
- `ingest_gcse` refuses a production API (`ciquis.com`, `aismartlearner.com`) unless `--allow-production` is passed. Do that only
  with explicit approval. Never commit downloaded or authored materials to git.

## The learning library and academic review

The learning library (topic files, curriculum maps, practice papers) lives outside git, for example `~/dev/ciquis-gcse-materials/library`.

```
python -m scripts.gcse.library validate --library DIR          # automatic checks; exit 1 on problems
python -m scripts.gcse.library report --library DIR            # coverage by area and topic
python -m scripts.gcse.library review-manifest --library DIR   # REVIEW_MANIFEST.json and .csv, one row per topic
python -m scripts.gcse.library build-manifest --library DIR --download-manifest MANIFEST   # what ingest_gcse reads
```

`validate` checks structure (every required section, matching question and answer counts, the original-material banner), the curriculum
map, placeholder text, and that every chemical equation balances. **It is not academic approval.**

A topic is approved for students only through a recorded human review in `DIR/reviews.json`:

```
{"reviews": {"mathematics/n6": {"outcome": "approved", "reviewer": "Name", "date": "2026-12-05", "notes": "", "sha256": "<checksum of the file reviewed>"}}}
```

Approval needs the reviewer's name, a date and the checksum of the file as reviewed. If the file is edited afterwards the approval is void
(`approval_void_file_changed`) until it is reviewed again. `build-manifest` uses this effective status, and `ingest_gcse` uploads original
material only when it is `approved`, and never with `--include-unreviewed` against production.

## Rolling back

Set `GCSE_ENABLED` to `false` (or unset it) on the backend and the web app and restart. Nothing needs deleting.
