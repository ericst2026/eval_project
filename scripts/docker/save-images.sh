#!/usr/bin/env bash
# Save the images to ONE file for an offline machine (guide: doc/user-guide/docker.html).
#   scripts/docker/save-images.sh [out.tar]     # default: outputs/docker/evalkit-images.tar
# Includes python:3.12-slim, so the offline machine can also rebuild the images, plus (if built)
# evalkit:0.1.0-hf and evalkit-sandbox:1.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:-outputs/docker/evalkit-images.tar}"
mkdir -p "$(dirname "$out")"
images=(evalkit:0.1.0 python:3.12-slim)
# optional images, saved when present: the hf variant and the code sandbox (sandbox backend: docker)
for optional in evalkit:0.1.0-hf evalkit-sandbox:1; do
  docker image inspect "$optional" >/dev/null 2>&1 && images+=("$optional")
done
docker save -o "$out" "${images[@]}"
sha256sum "$out" > "$out.sha256"
echo "saved ${images[*]} -> $out ($(du -h "$out" | cut -f1))"
