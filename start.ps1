param([int]$Port=8764,[ValidateSet('cpu','cuda')][string]$Device='cpu')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:MODEL_SANDBOX_DEVICE=$Device
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUTF8='1'
& "$PSScriptRoot/.venv/Scripts/python.exe" -m uvicorn sandbox.service:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
