# PostgreSQL tests

Use a newly initialized, disposable PostgreSQL database bound to IPv4
loopback. Set `TEST_DATABASE_URL` with an explicit port and a database name
ending in `_test` (or `_test_<suffix>`). Unset `DATABASE_URL` in the test
process. PostgreSQL tests are skipped without an explicit target, and the
SQLAlchemy guard rejects any attempted PostgreSQL connection in that mode.

The harness replaces the application database settings before importing the
app. It rejects non-loopback addresses, production-like database names, and
URL query options. Before opening a PostgreSQL connection it checks the
driver parameters. On every checkout it checks PostgreSQL's own database name,
server address and port before fixture setup, request handling, or cleanup can
use the connection. Keep the disposable cluster local and do not use a
loopback tunnel or proxy as the test endpoint.

CI passes the URL for its disposable PostgreSQL service. Remote database
testing is outside this harness.
