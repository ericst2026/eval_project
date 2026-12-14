#!/usr/bin/env bash
# Run any evalkit command in the container, as `python main.py <args>` would on the host.
#   scripts/docker/evalkit-docker.sh run --model mock --suite examples --start-mock --limit 3
#   EVALKIT_SERVICE=evalkit-hf scripts/docker/evalkit-docker.sh run --model qwen2.5-0.5b --suite smoke --limit 5
# Runs as your own user, so files in outputs/ belong to you.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p outputs
export EVALKIT_UID="${EVALKIT_UID:-$(id -u)}" EVALKIT_GID="${EVALKIT_GID:-$(id -g)}"
service="${EVALKIT_SERVICE:-evalkit}"
profile=()
[[ "$service" == "evalkit-hf" ]] && profile=(--profile hf)
exec docker compose "${profile[@]}" run --rm "$service" "$@"
