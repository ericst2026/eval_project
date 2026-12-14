#!/usr/bin/env bash
# Build the evalkit images offline (guide: doc/user-guide/docker.html).
#   scripts/docker/build.sh          # evalkit:0.1.0
#   scripts/docker/build.sh --hf     # also evalkit:0.1.0-hf (torch, for backend: hf)
set -euo pipefail
cd "$(dirname "$0")/../.."
docker image inspect python:3.12-slim >/dev/null 2>&1 || {
  echo "base image python:3.12-slim missing: docker load it first (scripts/docker/load-images.sh)" >&2; exit 1; }
docker compose build evalkit
if [[ "${1:-}" == "--hf" ]]; then
  docker compose --profile hf build evalkit-hf
fi
docker compose run --rm evalkit sandbox check
docker images evalkit
