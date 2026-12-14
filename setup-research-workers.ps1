param([string]$Python='D:/mamda/python.exe')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (!(Test-Path .compression-env/Scripts/python.exe)) { uv venv --python $Python .compression-env; if ($LASTEXITCODE) {exit $LASTEXITCODE} }
uv pip sync --python .compression-env/Scripts/python.exe --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple --index-strategy unsafe-best-match docs/research/compression-worker.lock.txt
if ($LASTEXITCODE) {exit $LASTEXITCODE}
if (!(Test-Path .inspect-env/Scripts/python.exe)) { uv venv --python $Python .inspect-env; if ($LASTEXITCODE) {exit $LASTEXITCODE} }
uv pip sync --python .inspect-env/Scripts/python.exe --default-index https://pypi.org/simple docs/research/inspect-worker.lock.txt
if ($LASTEXITCODE) {exit $LASTEXITCODE}
New-Item -ItemType Directory -Force benchmark-data | Out-Null
$data=Join-Path $PSScriptRoot 'benchmark-data/arc_easy_test.parquet'
$sha='4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177'
if (!(Test-Path -LiteralPath $data)) {
    curl.exe -fsSL --retry 3 --max-time 120 -o "$data.part" 'https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet'
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
    if ((Get-FileHash -LiteralPath "$data.part").Hash -ne $sha) {throw 'ARC-Easy SHA-256 不匹配'}
    Move-Item -LiteralPath "$data.part" -Destination $data
}
if ((Get-FileHash -LiteralPath $data).Hash -ne $sha) {throw 'ARC-Easy SHA-256 不匹配'}
