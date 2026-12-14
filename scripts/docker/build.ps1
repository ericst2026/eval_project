# Build the evalkit images offline (guide: doc/user-guide/docker.html).
#   powershell -File scripts\docker\build.ps1          # evalkit:0.1.0
#   powershell -File scripts\docker\build.ps1 -Hf      # also evalkit:0.1.0-hf (torch, for backend: hf)
param([switch]$Hf)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
docker image inspect python:3.12-slim *> $null
if ($LASTEXITCODE -ne 0) { throw "base image python:3.12-slim missing: docker load it first (scripts\docker\load-images.ps1)" }
docker compose build evalkit
if ($LASTEXITCODE -ne 0) { throw "build failed" }
if ($Hf) {
    docker compose --profile hf build evalkit-hf
    if ($LASTEXITCODE -ne 0) { throw "hf build failed" }
}
docker compose run --rm evalkit sandbox check
if ($LASTEXITCODE -ne 0) { throw "sandbox self-test failed" }
docker images evalkit
