# Database safety

Tests in this repository truncate tables. A check on the `POSTGRES_DB` setting does not protect a real database, because
`DATABASE_URL` takes precedence for the actual connection. The rules and guards below look at the real target.

## Rules

| Environment | Database | Credentials live in |
|---|---|---|
| Local development | Local Postgres, `studymind` | Developer's `.env` |
| Automated tests | Local or CI Postgres, name ending `_test` | None needed (CI uses throwaway values) |
| Staging | Its own Neon project, or `docker-compose.staging.yml` | Staging host only |
| Production | Production Neon project | Production host only |

- Never put a production URL in a local file, including `.env.production`.
- Use a separate Neon **project** for staging. A branch of the production project copies its data and its passwords.

## What the code enforces

1. `conftest.py` blanks `DATABASE_URL`, so tests ignore `.env`. It stops the run unless the resolved host is local and the database name ends in `_test`.
2. Every connection a test opens is asked for its real identity. Neon servers are refused, even through a tunnel.
3. Destructive fixtures call the same check. `scripts/seed_demo.py` refuses any non-local database.
4. A process with `APP_ENV=development` (the default) refuses any non-local database at startup, including one from `.env`. Operator
   scripts that must reach production need `APP_ENV=production` set on purpose.
5. The API refuses to delete an outdated search collection in production. It fails to start instead, so plan a re-index before changing that schema.

A branch that does not contain these changes is not protected. Rebase it before running its tests.

## Rotating the production password

Expect a brief interruption. Never paste a password into chat, tickets, commits or command arguments.

1. List every consumer of the current credential: the API host (`/srv/studymind/.env.prod` and `.env`), and any Render service or GitHub secret with a production `DATABASE_URL`.
2. Take a Neon snapshot or branch.
3. Create the `studymind_app` role (`sql/roles.sql`) on a Neon branch. Start the API against that branch and test login, upload, chat, quiz and account deletion.
4. Create the role in production and set its password with `\password`.
5. Update the consumers from step 1 to use `studymind_app`. Recreate the API container (`docker compose -f docker-compose.prod.yml up -d --no-deps api`); a plain restart does not re-read the env file.
6. Check `/api/health`, a login and an existing module.
7. Reset the `neondb_owner` password in Neon. This is what cuts off every old copy. Keep the new one in a password manager, for schema changes only.
8. Reset it on retained recovery and `_old_` branches too: they keep the old password.
9. Delete the server's `.env.prod.bak*` files.

To roll back before step 7, point the consumers back at the old URL.

## Rotating the other credentials

One at a time, checking the service after each.

| Credential | How | Effect |
|---|---|---|
| Typesense API key | Change `TYPESENSE_API_KEY` in `.env.prod`, recreate **both** containers | Search is briefly unavailable |
| OpenAI, Brevo, Cloudinary, Stripe | Create a new key, update the host, verify, then revoke the old key | None if done in that order |
| `JWT_SECRET_KEY` | Replace it, recreate the API container | Access tokens stop working; clients refresh automatically |
| Platform API keys | Issue a new key, update the partner, then deactivate the old one | None if done in that order |
| Root SSH deployment key | Replace with the restricted account in `deployment.md` | Old pipeline stops working |

## Schema changes after the switch

`studymind_app` cannot create tables. Startup only issues `CREATE TABLE` for missing tables, so normal starts work, but a release
that adds a table must have its SQL applied by the owner **before** deployment, or the API will not start.

## Recovery

1. Stop tests, agents and the API. 2. Create a Neon branch from just before the incident. 3. Compare its counts with production.
4. Restore the production branch **from its own history**. 5. Compare again, then restart the API. Keep both backup branches.
