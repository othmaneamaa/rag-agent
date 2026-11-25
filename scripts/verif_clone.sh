#!/usr/bin/env bash
# Rejoue le test de l'enseignant sur un clone frais (idem TP sentiment-app).
# Usage : bash scripts/verif_clone.sh https://github.com/<org>/rag-document.git
set -euo pipefail

URL="${1:-}"
if [ -z "$URL" ]; then
    echo "Usage : bash scripts/verif_clone.sh https://github.com/<org>/rag-document.git"
    exit 2
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

echo "Clonage dans $TMPDIR..."
git clone "$URL" "$TMPDIR/verif"
cd "$TMPDIR/verif"

echo "Creation venv et installation..."
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

echo "Diagnostic..."
python scripts/check_setup.py

echo "Tests..."
pytest -q

echo "Verif terminee avec succès."
