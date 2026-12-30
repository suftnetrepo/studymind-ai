# Platform study records

All paths below are under `/api/v1`. Send the existing course-scoped
`Authorization: Bearer st_…` token. The server derives the integration,
course and learner from it. Optional `course_id` and `user_id` assertions
must match. Existing server API-key callers must supply both IDs. POST
generation and chat accept those assertions in JSON. GET, DELETE and
quiz submission accept them as query parameters.

| Method and path | Request | Success response |
| --- | --- | --- |
| POST /chat | `message`, optional `complexity` and saved UUID `session_id` | 200 `{answer,sources,no_content_found,session_id}`. Omit session ID to use the active chat. |
| GET /sessions | None | 200 array of `{id,title,created_at,updated_at}`, newest activity first |
| GET /sessions/{id} | Saved chat UUID | 200 chat metadata plus `messages` ordered oldest first, each with `id,role,content,sources,created_at` |
| DELETE /sessions/{id} | Saved chat UUID | 204 |
| POST /quiz/generate | Optional `question_count` (1–20), `question_type` (mcq, short_answer, true_false), `topic`, `complexity` | 200 quiz detail plus `course_id,count` |
| GET /quiz/history/list | None | 200 array of `{id,title,status,score,question_count,created_at,scope}` |
| GET /quiz/{id} | Attempt UUID | 200 `{id,title,status,created_at,score,questions,scope}` |
| POST /quiz/{id}/submit | `{answers:[{question_id,answer}]}`, exactly one per question. Use option IDs for choice questions. | 200 `{attempt_id,score,total,correct,questions,scope}`. Score is a percentage. An already graded attempt returns 409. |
| POST /flashcards/generate | Optional `max_cards` (5–50), `topic`, `complexity` | 200 deck plus `course_id,count` |
| GET /flashcards | None | 200 array of decks |
| GET /flashcards/{id} | Deck UUID | 200 deck |
| DELETE /flashcards/{id} | Deck UUID | 204 |
| POST /summarise | Optional `topic`, `topics`, `complexity` | 200 summary plus `course_id`; replaces the saved summary for that topic |
| GET /summarise | None | 200 array of saved summaries, latest first |
| GET /summarise/{id} | Summary UUID | 200 summary |
| DELETE /summarise/{id} | Summary UUID | 204 |

Quiz questions contain `id,position,question,options`. Each option has
`id,text`. Only graded responses add `correct_answer,explanation,
student_answer,is_correct`. Older clients which relied on answer keys in
the generation response must move to server-side grading. Existing
`GET /chat/history` and `GET /summary` keep their legacy behavior.

A deck has `id,title,created_at,card_count,cards,scope`. Each card has
`id,position,front,back`. A summary has `id,content,summary,topic,
complexity,created_at`; `summary` is the legacy alias for `content`.
Summary history contains the latest saved version for each topic.

Absent or out-of-scope record IDs return 404. Invalid tokens and mismatched
explicit scope are rejected by platform auth. Expired or revoked policies
are rejected on reads and mutations. The same generation guards apply to all
four tool calls, including chat continuation. Listing, reading, deleting,
and grading require valid access and do not perform metered AI generation.

## Topics

Chat, quiz, flashcards and summary accept an optional `topics` list of up to
40 `{section, lecture}` titles, exactly as sent to `POST /courses/ingest`.
Omit `lecture` to select a whole chapter. Only those lectures are searched,
and every selected lecture contributes to the result. Without `topics` the
whole published course is searched.

`topic` is still accepted and is the wording saved and shown to the learner.
On its own, a `topic` that exactly names one lecture or chapter is limited to
it. Any other text remains a search phrase, as before.

If a selected topic has no study material, or is no longer in the course, the
request returns 422 before any allowance or model call:
`{"detail":{"code":"topic_unavailable","message":"…","topics":["Lab visit"]}}`.
Uploaded files are not linked to lectures, so they are only used when no
topic is selected.

## Saved scope

Quiz and deck responses, lists, details and grading results include
`scope: {course_id, topic, topics, requested_count, generated_count,
created_at}`. It is written once, in the same transaction as the record.
Records made before this version have `scope: null`; treat it as "not
recorded", never as the whole course. The additive table is
`platform_study_scopes`, created at startup. Keep it on rollback.

## Validation of generated items

Items are dropped, never repaired by guessing, when a question or card is
empty or repeated, a multiple-choice question has fewer than three options, a
blank or repeated option, or an answer key that matches no option. A reply cut
off mid-way keeps its complete items. `count` and `generated_count` are the
number actually saved and can be lower than the number requested.

If nothing usable remains, nothing is saved and the response is 422 with
`X-Generation-State: rejected`. The learner's allowance is returned. The model
cost stays on the Pass budget because it was really incurred. Send a new
operation ID to try again; repeating the old one returns 409 with
`state: "failed"` and never calls the model.

## Course content and readiness

`POST /courses/ingest` compares the outline with the published version and
does nothing when it is unchanged, so it is safe to call each time a course
opens. Text is split at lecture boundaries. A changed outline is indexed as a
new document while the published one keeps serving; readers switch in one
commit and never see both. If the update fails, the published version stays
and the same content is not retried for five minutes.

`GET /courses/status` adds:

| Field | Meaning |
| --- | --- |
| `error_code` | `no_content` (no lesson text or uploads; titles are not enough) or `index_failed` |
| `update` | `indexing` or `failed` while an older version is still being served, else null |
| `unavailable_topics` | `{section, lecture}` entries that have no study material |

Courses indexed before this version keep working and are re-indexed once, the
next time their outline is submitted. That uses embedding calls. Until then a
request with `topics` returns 422 rather than ignoring the selection.
