#!/usr/bin/env bash
# Deploys one version and goes back to the previous one if it does not get healthy.
#
#   scripts/deploy.sh <tag>
#
# To roll back by hand, deploy the older tag. BROKER_IMAGE selects another registry.
set -euo pipefail
cd "$(dirname "$0")/.."

tag=${1:?usage: scripts/deploy.sh <tag>}
image=${BROKER_IMAGE:-gpu-job-broker}

start() { # image, tag
  BROKER_IMAGE=$1 BROKER_TAG=$2 docker compose up -d --no-build --wait --wait-timeout 60 broker
}

# Fetch first: if the version does not exist, nothing has been touched yet.
docker image inspect "$image:$tag" >/dev/null 2>&1 || docker pull "$image:$tag"

previous=""
container=$(docker compose ps -q broker)
if [ -n "$container" ]; then
  previous=$(docker inspect -f '{{.Config.Image}}' "$container")
  echo "running now: $previous"
  docker compose exec -T broker python -m broker.backup save
fi

if ! start "$image" "$tag"; then
  echo "FAILED: $image:$tag did not become healthy" >&2
  docker compose logs --tail 20 broker >&2
  if [ -n "$previous" ]; then
    echo "going back to $previous" >&2
    start "${previous%:*}" "${previous##*:}"
  fi
  exit 1
fi

# Remember the version, so that a plain "docker compose up" keeps using it.
touch .env
{ grep -vE '^BROKER_(IMAGE|TAG)=' .env || true; } >.env.new
printf 'BROKER_IMAGE=%s\nBROKER_TAG=%s\n' "$image" "$tag" >>.env.new
mv .env.new .env
echo "deployed $image:$tag"
