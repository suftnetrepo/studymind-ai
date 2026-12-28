# Production deployment

Merging to `main` no longer deploys. To release: **Actions → Deploy to Production → Run workflow** on `main`. Lint, typecheck, unit
and integration checks run first. If they pass, a reviewer approves, and the server deploys that exact commit. If the health check
fails, the server goes back to the previous commit.

## One-time setup

Do this in order. Until it is finished the workflow fails safely, before contacting the server.

### 1. Server account (as an administrator)

```bash
adduser --system --group --shell /bin/sh --home /home/studymind-deploy studymind-deploy
install -o root -g root -m 0755 /srv/studymind/ops/deploy/studymind-deploy.sh /usr/local/sbin/studymind-deploy
echo 'studymind-deploy ALL=(root) NOPASSWD: /usr/local/sbin/studymind-deploy' > /etc/sudoers.d/studymind-deploy
chmod 0440 /etc/sudoers.d/studymind-deploy && visudo -cf /etc/sudoers.d/studymind-deploy
install -d -o studymind-deploy -g studymind-deploy -m 0700 /home/studymind-deploy/.ssh
```

Create a new key pair away from the server and put this single line in `/home/studymind-deploy/.ssh/authorized_keys`:

```
restrict,command="sudo /usr/local/sbin/studymind-deploy \"$SSH_ORIGINAL_COMMAND\"" ssh-ed25519 AAAA... github-deploy
```

`restrict` and `command=` mean the key cannot open a shell or run anything else. Do **not** add this account to the `docker` group:
that is equivalent to root. The installed script is a copy, so a merged change to it takes effect only after an administrator
reinstalls it.

### 2. GitHub environment

**Settings → Environments → New environment → `production`**

- Required reviewers: at least one person.
- Deployment branches: `main` only.
- Environment secrets: `DEPLOY_HOST`, `DEPLOY_SSH_KEY`, and `DEPLOY_KNOWN_HOSTS` (the server's host key line, checked on the server
  console, not just taken from `ssh-keyscan`).

### 3. Protect `main`

Require a pull request and these checks: `Lint`, `Typecheck`, `Unit tests`, `Integration tests`.

### 4. Remove the old access

After one successful deployment, delete the repository secrets `DO_HOST` and `DO_SSH_KEY`, and remove that key from root's
`authorized_keys`.

If a Render service is connected to this repository, turn off its automatic deployment in the dashboard as well.

## Releasing before the setup is finished

An administrator can run the same script by hand: `/usr/local/sbin/studymind-deploy <full commit id>`.

# Network exposure

Only nginx (80/443) and SSH should be reachable from the internet. `docker-compose.prod.yml` now publishes the API (8000) and
Typesense (8108) on `127.0.0.1` only. Docker-published ports bypass UFW, so the binding matters even when UFW is on.

**Before applying**, on the server:

1. `grep -RhE 'proxy_pass|proxy_set_header' /etc/nginx/sites-enabled/ /etc/nginx/conf.d/` must point at `127.0.0.1:8000` or `localhost:8000`.
2. `grep -E '^TYPESENSE_(HOST|URL|PORT)=' /srv/studymind/.env.prod` must use the service name, `TYPESENSE_HOST=typesense`. A public
   or Docker-bridge address stops working once the port is loopback-only, and the API will not start.
3. Confirm nothing outside the server uses port 8000 or 8108 directly.

**Apply** (a short interruption). The normal deployment only recreates the API, so Typesense needs this once:

```bash
cd /srv/studymind && docker compose -f docker-compose.prod.yml up -d
```

Never add `-v` to a `down` command: it deletes the search index volume.

**Second layer:** a DigitalOcean Cloud Firewall that allows inbound 80, 443 and 22 only. It filters traffic before Docker sees it.
GitHub-hosted runners have no fixed addresses, so 22 stays open for key-only logins unless you move to a self-hosted runner.

**Check** from another machine: `curl -m 5 http://SERVER:8000/api/health` and `curl -m 5 http://SERVER:8108/health` must both fail,
and the public HTTPS health check must still return `ok`.

**Undo:** restore the previous `ports:` lines and run the same `up -d`.
