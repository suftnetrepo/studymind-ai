# Platform release hardening

## Shared preparation

The prior check reused completed content but queued work independently per learner during first access. Registration now holds the existing integration/course transaction lock until the module metadata claim and learner registration commit together. The claim contains a content digest, reusable document ID, active bit and a 120-second deadline. Equivalent callers join. A different version gets 409 while work is active. A separate PostgreSQL advisory transaction lock protects the background operation through completion. Status polling can fail an expired, unlocked claim. Retry resubmits the authorised outline. No raw outline is stored in the claim.

Search upserts use repeatable IDs and reject incomplete imports. PostgreSQL and Typesense do not share a transaction. A crash can leave transient search state until recovery. A disconnected worker may already have consumed provider work. This is not a guarantee of exactly-once provider billing. An active database lock also outlives the queue deadline until the connection terminates. Monitor stalls and retry failed preparation. Drain pre-change workers before relying on this protocol.

## Quiz

The platform submission endpoint now checks the locked attempt's generated state, exact question set, strict answer shape, length, duplicates and option membership before grading. Only submitted records expose keys. The existing session JSON stays unchanged. POST /api/v1/auth/session advertises X-Quiz-Contract server-grade-v1 in the response headers. Browser-origin quiz generation without that capability request header gets 409 with refresh guidance before reservation. This header conveys capability only. Authorisation still comes from platform identity and record ownership.

## Local verification

Disposable PostgreSQL, local Typesense 0.25.2 and synthetic embeddings. Three independent ASGI worker processes (81481, 81541, 81546) registered Alice, Bob and Cara on one module while the first was blocked. One ingest invocation. After exit 73 between search write and database commit, simulated lease expiry, restart and replay, one latest document and one live search chunk remained. The test uses one synthetic chunk. It does not measure real embedding cost.

176 passed, 1 skipped across test_v1_platform, test_v1_documents, test_v1_usage_policy, test_platform_workers and test_db_safety. The missing-target test passed separately with no DSN. The branch includes the existing merged database-test safeguards for safe standalone execution. No production access or external model requests.
