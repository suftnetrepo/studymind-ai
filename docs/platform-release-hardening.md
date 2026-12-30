# Platform release hardening

## Shared preparation

The prior check reused completed content but queued work independently per learner during first access. Registration now holds the existing integration/course transaction lock until the module metadata claim and learner registration commit together. The claim contains a content digest, reusable document ID, active bit and a 120-second deadline. Equivalent callers join. A different version gets 409 while work is active. A separate PostgreSQL advisory transaction lock protects the background operation through completion. Status polling can fail an expired, unlocked claim. Retry resubmits the authorised outline. No raw outline is stored in the claim.

Search upserts use repeatable IDs and reject incomplete imports. PostgreSQL and Typesense do not share a transaction. A crash can leave transient search state until recovery. A disconnected worker may already have consumed provider work. This is not a guarantee of exactly-once provider billing. An active database lock also outlives the queue deadline until the connection terminates. Monitor stalls and retry failed preparation. Drain pre-change workers before relying on this protocol.

## Quiz

The platform submission endpoint now checks the locked attempt's generated state, exact question set, strict answer shape, length, duplicates and option membership before grading. Only submitted records expose keys. The existing session JSON stays unchanged. POST /api/v1/auth/session advertises X-Quiz-Contract server-grade-v1 in the response headers. Browser-origin quiz generation without that capability request header gets 409 with refresh guidance before reservation. This header conveys capability only. Authorisation still comes from platform identity and record ownership.

## Local verification

Disposable PostgreSQL, local Typesense 0.25.2 and synthetic embeddings. Three independent ASGI worker processes (81481, 81541, 81546) registered Alice, Bob and Cara on one module while the first was blocked. One ingest invocation. After exit 73 between search write and database commit, simulated lease expiry, restart and replay, one latest document and one live search chunk remained. The test uses one synthetic chunk. It does not measure real embedding cost.

176 passed, 1 skipped across test_v1_platform, test_v1_documents, test_v1_usage_policy, test_platform_workers and test_db_safety. The missing-target test passed separately with no DSN. The branch includes the existing merged database-test safeguards for safe standalone execution. No production access or external model requests.

## Final readiness review — supersedes the earlier recovery notes

Release remains blocked. Local checks passed on disposable PostgreSQL, loopback Typesense 0.25.2 and synthetic models. 221 tests passed across platform, usage policy, worker restart, documents, history, summary, topic, RAG fallback and OpenAI bounds. A separate local FastAPI matrix compared the d78ac17 router with this router against shared test dependencies. Only the legacy route returned the synthetic correct_answer before grading. Never route browser quiz traffic to those legacy workers.

### Operation and accounting contract

POST /api/v1/auth/session returns X-Generation-Contract operation-v1 and X-Quiz-Contract server-grade-v1 as headers. POST /chat, /quiz/generate, /flashcards/generate and /summarise under /api/v1 accept a UUID Idempotency-Key and matching JSON operation_id. A supplied body ID without its matching header is refused. Legacy callers omitting both have no replay protection. Upgrade all workers before advertising support through a gateway. Disable automatic POST retries at every layer.

The platform_generations table is additive via the existing startup metadata creation. It stores SHA-256 of the Python json.dumps list [str(api_key.id), platform_course_id, platform_user_id, str(operation_uuid)] as scope_key, a validated input fingerprint, feature, creation time, optional Pass event and result IDs. Use the internal integration UUID, never the API secret. No prompt, key or answer is stored here. Retain the row while replays remain possible. No automatic expiry.

* A transaction lock serialises matching scope keys. The fence commits with usage reservation and counter increment, or alone for unrestricted sessions. A concurrent duplicate cannot enter generation. Different input on the same key returns 409.
* Keyed model completions use max_retries=0. This does not control embedding retries, infrastructure or provider behaviour. A successful completion settles measured cost or the configured estimate. Exceptions release the daily allowance while retaining reported model cost. A stale reservation can be charged at its estimate on a later reservation after ten minutes. Neither counters nor estimates prove a provider invoice.
* Chat commits the question before inference. Completion settlement precedes saving the answer or study record. The result marker commits with the saved write. A repeated request checks the marker and event, returning HTTP 409 detail.state saved or uncertain without invoking a model. Saved denotes a historical commit, not ongoing availability. A missing marker after settlement, a released event or an active reservation stays fenced. No automatic regeneration or refund.

### Operator checks

1. Obtain the operation ID, integration UUID, course, student, feature and UTC interval from authorised support context. Never request bearer tokens. Derive scope_key as above. Inspect the operation and its event using a read-only account.

```sql
SELECT g.created_at, g.feature, g.result_id, g.event_id, e.status,
       e.usage_date, e.cost_micro_usd, e.note, e.completed_at
FROM platform_generations g LEFT JOIN usage_events e ON e.id = g.event_id
WHERE g.scope_key = :scope_key;
```

2. Confirm identity and entitlement again. Match the record to the scoped chat session and assistant message, quiz attempt, deck or topic summary. Check for later deletion or replacement. Compare policy counter, event and provider usage records independently. A saved marker with committed usage needs history lookup only. An event without a result requires investigation. A missing event on a Pass is not evidence of no charge. Never infer an invoice from a timeout.
3. Escalate unresolved provider outcomes and stale or inconsistent events for authorised billing review. Keep the original ID fenced. Any adjustment or deliberate replacement requires separate approval and an audit record. Never delete the fence or automatically retry with a new key. No external billing service was exercised.

### Index recovery

A replacement claim leaves the published version serving: retrieval is limited to the published document IDs, so an unfinished replacement is never searched. A course that has never been published stays indexing. Incomplete embedding batches and partial imports fail. The worker reads back the exact scoped Typesense chunk IDs before retiring the previous document and publishing readiness. The overlap test held one leader and two followers, then killed a replacement worker after a search write. All three rows remained ready on the published version, and none of the replacement was searched. The test removed the uncommitted search chunk, simulated expiry, retried and replayed. It recovered the same document ID with one latest version and one live chunk.

1. Inspect the module course_index claim, timestamps, PlatformCourse statuses and worker connection. Do not bypass a live lock. Allow 120 seconds from registration for an abandoned claim, plus polling, retry and reindex time. A live lock has no fixed recovery bound.
2. Poll the authorised status endpoint after expiry. An unlocked abandoned operation becomes failed. Resubmit the same authorised outline through normal ingestion. Never upload partial text or change student scope. The same digest reuses the uncommitted document ID. Verify all participating learners, one latest link and the exact DocumentChunk.typesense_id set against the module/document filter. Do not count unrelated uploaded materials.
3. If mismatch persists, quarantine the course and inspect the source, worker logs and search schema. Do not drop or recreate the collection. A ready-state loss occurring after publication needs separate operator investigation. An unchanged ready digest can skip reingestion. Do not rely on a blind retry to repair post-publication loss.

**Blockers** include old workers that ignore claims, in-flight reads admitted immediately before replacement, unverified gateway behaviour and uncertain provider outcomes without a rehearsed billing process. **Limitations** include on-demand recovery, synthetic single-chunk coverage and the absence of a cross-store transaction. Drain before replacement where consistency is critical. Preserve the operation table, events and claims on rollback. Do not let older workers resume generation or indexing until the compatibility checks are repeated.

## Student recovery and progress

Provision the additive platform_generation_status and platform_deck_cursors tables and lookup index from the ORM schema before routing traffic to upgraded workers. Keep them on rollback. No historical operation IDs can be recovered from the old one-way scope hash alone.

All paths below are relative to /api/v1 and inherit the platform integration, course and student scope.

- GET /generations/{feature} accepts an optional record_id UUID. Returns up to 20 newest operation_id, record_id, created_at and state entries for chat, quiz, flashcards or summary. Completed requires a saved result and settled usage. Processing becomes uncertain after three minutes without settlement. Local preflight failures with no reservation or zero-cost release (failed) and unusable model replies (rejected) are safely retryable under a new operation ID. Recheck saved records and usage by operation reference before any manual intervention. Never clear an uncertain fence solely because of elapsed time. A released Pass reservation alone does not prove absence of provider charges.
- POST /quiz/{id}/draft takes question_id and answer. Read draft on the ungraded question. Submission replaces draft answers through the original grading path and closes writes.
- POST /flashcards/{id}/review takes zero-based index and action (move, review or restart). Read reviewed on each saved card and resume at the saved position. Only restart clears reviewed cards.

Progress writes lock the parent record and do not invoke generation. Concurrent client edits are last committed write wins. Recovery applies to keyed generations on upgraded workers. Identical unresolved requests are blocked across fresh keys, while a different prompt or changed generation settings are distinct operations.
