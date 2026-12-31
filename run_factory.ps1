$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.runtime\python.exe'
if (-not (Test-Path $python)) { throw 'The portable Python runtime is missing.' }
& $python -m streamlit run app.py @args
exit $LASTEXITCODE
