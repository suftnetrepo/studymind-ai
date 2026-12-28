#!/bin/bash
# Deploys one commit of main. Installed on the server as root:root 0755 at /usr/local/sbin/studymind-deploy.
# The studymind-deploy account can run this script through sudo and nothing else. See docs/deployment.md.
set -euo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

sha="${1:-}"
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "Refusing: expected a full commit id" >&2; exit 2; }

exec 9>/run/studymind-deploy.lock
flock -n 9 || { echo "Refusing: another deployment is running" >&2; exit 3; }

cd /srv/studymind
compose=(docker compose -f docker-compose.prod.yml)

git fetch --quiet origin main
git merge-base --is-ancestor "$sha" origin/main || { echo "Refusing: commit is not on main" >&2; exit 4; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "Refusing: tracked files were edited on the server" >&2; exit 5; }
previous=$(git rev-parse HEAD)

healthy() {
  for _ in $(seq 1 12); do
    sleep 5
    curl -fsS -m 5 http://127.0.0.1:8000/api/health 2>/dev/null | grep -q '"status":"ok"' && return 0
  done
  return 1
}

release() { git checkout --quiet --detach "$1" && "${compose[@]}" build api && "${compose[@]}" up -d --no-deps api; }

echo "Deploying $sha (current: $previous)"
if release "$sha" && healthy; then
  echo "Deployed $sha"
  exit 0
fi

# Container logs are not printed: Actions logs can be public. Read them on the server with: docker logs studymind_api
echo "Deployment failed. Returning to $previous" >&2
if release "$previous" && healthy; then echo "Rolled back" >&2; else echo "ROLLBACK FAILED: the API needs attention now" >&2; fi
exit 1
