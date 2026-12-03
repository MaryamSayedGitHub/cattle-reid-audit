# Windows PowerShell: one command for setup check + full pipeline + tests.
#   .\run_all.ps1 -Kit "D:\path\to\CVCY-DBG2"            (add -SkipTests to skip pytest)
param([Parameter(Mandatory = $true)][string]$Kit, [switch]$SkipTests)
$ErrorActionPreference = "Stop"
$env:KIT = $Kit
Set-Location $PSScriptRoot
uv sync
uv run python src\check_env.py
uv run python run_all.py
if (-not $SkipTests) { uv run pytest -q }
Write-Host "All done. Report: report\audit_report.pdf"
