"""rag_agent - Package principal de l'agent RAG.

Ce package fournit:
- ingestion: indexation du corpus PIAF
- recherche: recherche sémantique dans ChromaDB
- generation: génération de réponses avec citations
- api: API FastAPI /search et /ask
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

# Version du package
__version__ = "0.1.0"
