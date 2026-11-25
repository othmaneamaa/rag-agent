# Mise en place complète du poste pour le projet RAG (Windows PowerShell).
# Usage : powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
cd "$PSScriptRoot/.."

Write-Host "1/4 Verification de Python"
$PY = Get-Command python3.11 -ErrorAction SilentlyContinue
if (-not $PY) { $PY = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $PY) { $PY = Get-Command python }
& $PY --version

Write-Host "2/4 Creation de l'environnement virtuel"
if (-not (Test-Path ".venv")) { & $PY -m venv .venv }
.venv\Scripts\Activate.ps1

Write-Host "3/4 Installation des dependances"
& $PY -m pip install --upgrade pip
pip install -r requirements.txt
pip freeze > requirements.lock

Write-Host "4/4 Diagnostic"
& $PY scripts/check_setup.py
