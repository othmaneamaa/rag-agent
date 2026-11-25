#!/usr/bin/env bash
# Initialise et pousse le depot, en refusant de commiter .venv/ (idem TP sentiment-app).
# Usage : bash scripts/init_depot.sh <url>
set -euo pipefail

URL="${1:-}"
if [ -z "$URL" ]; then
    echo "Usage : bash scripts/init_depot.sh https://github.com/<org>/rag-document.git"
    exit 2
fi

if git status --porcelain | grep -q '^\?\? .venv/'; then
    echo "ERREUR : .venv/ est presente et n'est pas ignoree. Verifiez .gitignore."
    exit 1
fi

git init
git add -A
git commit -m "Semaine 1 : structure du depot et kit projet RAG"
git branch -M main
git remote add origin "$URL"
git push -u origin main
echo "Depot initialise et pousse avec succès."
