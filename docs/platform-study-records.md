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
| GET /quiz/history/list | None | 200 array of `{id,title,status,score,question_count,created_at}` |
| GET /quiz/{id} | Attempt UUID | 200 `{id,title,status,created_at,score,questions}` |
| POST /quiz/{id}/submit | `{answers:[{question_id,answer}]}`, exactly one per question. Use option IDs for choice questions. | 200 `{attempt_id,score,total,correct,questions}`. Score is a percentage. An already graded attempt returns 409. |
| POST /flashcards/generate | Optional `max_cards` (5–50), `topic`, `complexity` | 200 deck plus `course_id,count` |
| GET /flashcards | None | 200 array of decks |
| GET /flashcards/{id} | Deck UUID | 200 deck |
| DELETE /flashcards/{id} | Deck UUID | 204 |
| POST /summarise | Optional `topic`, `complexity` | 200 summary plus `course_id`; replaces the saved summary for that topic |
| GET /summarise | None | 200 array of saved summaries, latest first |
| GET /summarise/{id} | Summary UUID | 200 summary |
| DELETE /summarise/{id} | Summary UUID | 204 |

Quiz questions contain `id,position,question,options`. Each option has
`id,text`. Only graded responses add `correct_answer,explanation,
student_answer,is_correct`. Older clients which relied on answer keys in
the generation response must move to server-side grading. Existing
`GET /chat/history` and `GET /summary` keep their legacy behavior.

A deck has `id,title,created_at,card_count,cards`. Each card has
`id,position,front,back`. A summary has `id,content,summary,topic,
complexity,created_at`; `summary` is the legacy alias for `content`.
Summary history contains the latest saved version for each topic.

Absent or out-of-scope record IDs return 404. Invalid tokens and mismatched
explicit scope are rejected by platform auth. Expired or revoked policies
are rejected on reads and mutations. The same generation guards apply to all
four tool calls, including chat continuation. Listing, reading, deleting,
and grading require valid access and do not perform metered AI generation.
No storage migration or additional indexing is required.
