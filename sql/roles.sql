-- Least-privilege login role for the production API. NOT applied automatically.
-- Run by hand as the database owner, on a Neon branch first. See docs/database-safety.md.
--   psql "$OWNER_URL" --set=ON_ERROR_STOP=1 -f sql/roles.sql
--   then, interactively, so the password is not stored in a file or shell history:   \password studymind_app
BEGIN;

CREATE ROLE studymind_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;

-- Read and write rows only. TRUNCATE is a separate privilege and is deliberately not granted; DROP and ALTER need ownership.
GRANT USAGE ON SCHEMA public TO studymind_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO studymind_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO studymind_app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON TABLE public._prisma_migrations FROM studymind_app;

-- Tables the owner creates later get the same access.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO studymind_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO studymind_app;

COMMIT;

-- Check: every row must read f | f
SELECT tablename,
       has_table_privilege('studymind_app', format('public.%I', tablename), 'TRUNCATE') AS can_truncate,
       has_schema_privilege('studymind_app', 'public', 'CREATE')                        AS can_create
FROM pg_tables WHERE schemaname = 'public' ORDER BY 1;
