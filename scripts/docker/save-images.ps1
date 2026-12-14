# Save the images to ONE file for an offline machine (guide: doc/user-guide/docker.html).
#   powershell -File scripts\docker\save-images.ps1 [-Out D:\transfer\evalkit-images.tar]
# Includes python:3.12-slim, so the offline machine can also rebuild the images, plus (if built)
# evalkit:0.1.0-hf and evalkit-sandbox:1.
param([string]$Out = "outputs\docker\evalkit-images.tar")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
$images = @("evalkit:0.1.0", "python:3.12-slim")
# optional images, saved when present: the hf variant and the code sandbox (sandbox backend: docker)
foreach ($optional in @("evalkit:0.1.0-hf", "evalkit-sandbox:1")) {
    docker image inspect $optional *> $null
    if ($LASTEXITCODE -eq 0) { $images += $optional }
}
docker save -o $Out @images
if ($LASTEXITCODE -ne 0) { throw "docker save failed" }
$hash = (Get-FileHash $Out -Algorithm SHA256).Hash.ToLower()
# "<hash>  <name>" + LF (no CR), so `sha256sum -c` on Linux reads it too
[IO.File]::WriteAllText((Join-Path (Resolve-Path (Split-Path $Out)) "$(Split-Path $Out -Leaf).sha256"),
    "$hash  $(Split-Path $Out -Leaf)`n", [Text.Encoding]::ASCII)
"saved $($images -join ', ') -> $Out ({0:N2} GB)" -f ((Get-Item $Out).Length / 1GB)
