#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="/home/ubuntu/PRForm"
expected_sha="${1:?expected commit SHA required}"
runtime_dir="$project_dir/var"
status_file="$runtime_dir/deploy-status"
log_file="$runtime_dir/deploy.log"
pid_file="$runtime_dir/deploy.pid"

mkdir -p "$runtime_dir"

if [[ -s "$pid_file" ]]; then
  previous_pid="$(<"$pid_file")"
  if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
    echo "A PRForm deployment is already running (PID $previous_pid)." >&2
    exit 1
  fi
  rm -f "$pid_file"
fi

printf 'running %s\n' "$expected_sha" > "$status_file"
setsid bash "$project_dir/scripts/run-deploy-ec2.sh" "$expected_sha" \
  </dev/null > "$log_file" 2>&1 &
deployment_pid=$!
printf '%s\n' "$deployment_pid" > "$pid_file"

echo "Started detached PRForm deployment (PID $deployment_pid)."
