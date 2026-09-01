#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="/home/ubuntu/PRForm"
expected_sha="${1:?expected commit SHA required}"
runtime_dir="$project_dir/var"
status_file="$runtime_dir/deploy-status"
pid_file="$runtime_dir/deploy.pid"

mkdir -p "$runtime_dir"

finish() {
  local exit_code=$?
  if [[ "$exit_code" -eq 0 ]]; then
    printf 'success %s\n' "$expected_sha" > "$status_file"
  else
    printf 'failed %s\n' "$expected_sha" > "$status_file"
  fi
  rm -f "$pid_file"
  return "$exit_code"
}
trap finish EXIT

bash "$project_dir/scripts/deploy-ec2.sh"
