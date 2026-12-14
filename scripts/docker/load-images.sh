#!/usr/bin/env bash
# Load the images saved by save-images.sh on an offline machine (guide: doc/user-guide/docker.html).
#   scripts/docker/load-images.sh [evalkit-images.tar]
set -euo pipefail
cd "$(dirname "$0")/../.."
in="${1:-outputs/docker/evalkit-images.tar}"
if [[ -f "$in.sha256" ]]; then
  (cd "$(dirname "$in")" && sha256sum -c "$(basename "$in").sha256")
fi
docker load -i "$in"
docker compose run --rm evalkit sandbox check
