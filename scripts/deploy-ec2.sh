#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="/home/ubuntu/PRForm"
cd "$project_dir"

docker compose --env-file .env.aws -f docker-compose.aws.yml up -d --build

for attempt in {1..24}; do
  if curl --fail --silent --show-error http://127.0.0.1:8000/healthz; then
    exit 0
  fi
  sleep 5
done

docker compose --env-file .env.aws -f docker-compose.aws.yml ps
exit 1
