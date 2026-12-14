# Load the images saved by save-images on an offline machine (guide: doc/user-guide/docker.html).
#   powershell -File scripts\docker\load-images.ps1 [-In D:\transfer\evalkit-images.tar]
param([string]$In = "outputs\docker\evalkit-images.tar")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
if (Test-Path "$In.sha256") {
    $expected = (Get-Content "$In.sha256").Split(" ")[0]
    $actual = (Get-FileHash $In -Algorithm SHA256).Hash.ToLower()
    if ($expected -ne $actual) { throw "checksum mismatch: $In is damaged or incomplete" }
    "checksum ok"
}
docker load -i $In
if ($LASTEXITCODE -ne 0) { throw "docker load failed" }
docker compose run --rm evalkit sandbox check
