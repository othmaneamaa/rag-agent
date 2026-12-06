# Raccourcis du projet RAG (idem TP sentiment-app)
# Linux, macOS et Git Bash ; sous Windows, lancez les commandes directement
# ou utilisez scripts\setup.ps1.

.PHONY: help setup check test test-env lint typecheck build ingest ingest-piaf ingest-combined ingest-ieee query download-piaf download verif clean eval-piaf eval-combined eval-ieee pipeline mlflow promote

help:
	@echo "Cibles disponibles :"
	@echo "  make setup            installe le venv, les dependances, puis diagnostique"
	@echo "  make check            lance le diagnostic lisible"
	@echo "  make test             lance les tests pytest"
	@echo "  make test-env         lance les tests d'environnement"
	@echo "  make download-piaf    telecharge le dataset PIAF (French Wikipedia Q&A)"
	@echo "  make ingest-piaf      ingere PIAF (paragraphes + embeddings + vector store)"
	@echo "  make ingest-combined  ingere PIAF + arXiv dans la meme collection ChromaDB"
	@echo "  make ingest-ieee      indexe les PDF ieee_*.pdf dans une collection separée"
	@echo "  make query            pose une question au RAG (usage: make query Q=\"...\")"
	@echo "  make api              lance l'API FastAPI (http://127.0.0.1:8000)"
	@echo "  make ui               lance l'interface Streamlit (http://localhost:8501)"
	@echo "  make eval-piaf        evalue le RAG sur PIAF (Recall@1,3, MRR@10)"
	@echo "  make eval-combined    evalue le RAG sur PIAF + arXiv"
	@echo "  make eval-ieee        teste les questions de reference IEEE"
	@echo "  make pipeline         rejoue le pipeline DVC"
	@echo "  make mlflow           lance l'interface MLflow"
	@echo "  make promote          applique la promotion selon le seuil"
	@echo "  make lint             execute ruff"
	@echo "  make typecheck        execute mypy"
	@echo "  make build            construit la roue Python"
	@echo "  make verif            rejoue le test sur un clone frais (verif URL=...)"
	@echo "  make clean            supprime les caches (garde le venv)"

setup:
	bash scripts/setup.sh

check:
	.venv/bin/python scripts/check_setup.py

test:
	.venv/bin/python -m pytest -q

test-env:
	.venv/bin/python -m pytest tests/test_environment.py -q

download:
	.venv/bin/python src/download_data.py

download-piaf:
	.venv/bin/python src/download_piaf.py

ingest:
	.venv/bin/python src/ingest.py

ingest-piaf:
	.venv/bin/python src/ingest_piaf.py

ingest-combined:
	.venv/bin/python src/ingest_combined.py

ingest-ieee:
	.venv/bin/python src/ingest_ieee.py

eval-piaf:
	.venv/bin/python src/evaluate_rag_piaf.py

eval-combined:
	.venv/bin/python src/evaluate_combined.py

eval-ieee:
	.venv/bin/python src/evaluate_ieee.py

pipeline:
	dvc repro

mlflow:
	MLFLOW_TRACKING_URI=sqlite:///mlflow.db .venv/bin/python -m mlflow ui --backend-store-uri sqlite:///mlflow.db

promote:
	.venv/bin/python src/promote_rag.py

lint:
	.venv/bin/python -m ruff check .

typecheck:
	.venv/bin/python -m mypy app rag src

build:
	.venv/bin/python -m build --wheel

query:
	@test -n "$(Q)" || (echo "Usage : make query Q=\"votre question\""; exit 2)
	.venv/bin/python src/query.py "$(Q)"

api:
	.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

ui:
	.venv/bin/streamlit run ui/app_streamlit.py

verif:
	@test -n "$(URL)" || (echo "Usage : make verif URL=https://github.com/<org>/rag-document.git"; exit 2)
	bash scripts/verif_clone.sh $(URL)

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
