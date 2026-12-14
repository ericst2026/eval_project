# Run any evalkit command in the container, as `python main.py <args>` would on the host.
#   powershell -File scripts\docker\evalkit-docker.ps1 run --model mock --suite examples --start-mock --limit 3
#   powershell -File scripts\docker\evalkit-docker.ps1 -Hf run --model qwen2.5-0.5b --suite smoke --limit 5
param([switch]$Hf, [Parameter(ValueFromRemainingArguments = $true)][string[]]$EvalkitArgs)
Set-Location (Join-Path $PSScriptRoot "..\..")
New-Item -ItemType Directory -Force outputs | Out-Null
if ($Hf) { docker compose --profile hf run --rm evalkit-hf @EvalkitArgs }
else { docker compose run --rm evalkit @EvalkitArgs }
exit $LASTEXITCODE
