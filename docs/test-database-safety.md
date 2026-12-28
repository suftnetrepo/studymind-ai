# PostgreSQL tests

Use a newly initialized, disposable PostgreSQL database bound to IPv4
loopback. Set `TEST_DATABASE_URL` with an explicit port and a database name
ending in `_test` (or `_test_<suffix>`). Unset `DATABASE_URL` in the test
process. Set `TEST_POSTGRES_DATA_DIR` to the local cluster's private, user-owned
data directory. PostgreSQL tests are skipped without an explicit target outside CI, and the
SQLAlchemy guard rejects any attempted PostgreSQL connection in that mode.

The harness replaces the application database settings before importing the
app. It rejects non-loopback addresses, production-like database names, and
URL query options. Before opening a PostgreSQL connection it checks the
driver parameters. On every checkout it checks PostgreSQL's own database name,
server address, port and data directory before fixture setup, request handling,
or cleanup can use the connection. The local directory must contain a live
postmaster PID file for the approved port. The PostgreSQL backend PID must
also be a child of that postmaster in the local process table. A loopback
forward to a remote cluster cannot normally satisfy those checks. Use a
freshly initialized cluster.

CI starts its own local cluster and requires a test URL. Remote database
testing is outside this harness. The SQLAlchemy guard does not sandbox
arbitrary direct drivers, custom connection creators or subprocesses.
