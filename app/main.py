"""API FastAPI pour l'agent RAG (question/réponse avec citations).

Endpoints :
  GET  /           - santé de l'API
  GET  /search     - recherche de passages (sans génération LLM)
  POST /ask        - pose une question, retourne réponse + citations
  GET  /sources    - liste les documents indexés

Datasets supportés : PIAF (French Wikipedia) + arXiv (scientific papers).
"""
from pathlib import Path
import sys

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.query import chercher
from src.generate import repondre

app = FastAPI(title="Agent de recherche documentaire (RAG)", version="2.0.0")


class Question(BaseModel):
    question: str
    k: int = 4


class Passage(BaseModel):
    texte: str
    source: str
    page: int
    distance: float
    dataset: str | None = None


class ReponseSearch(BaseModel):
    question: str
    passages: list[Passage]


class Source(BaseModel):
    source: str
    page: int


class ReponseAsk(BaseModel):
    question: str
    reponse: str
    sources: list[Source]
    passages: list[Passage] | None = None


@app.get("/")
def racine():
    return {
        "nom": "Agent de recherche documentaire (RAG)",
        "version": "2.0.0",
        "datasets": ["PIAF (French Wikipedia)", "arXiv (Computer Science)"],
        "embedding_model": "intfloat/multilingual-e5-small",
        "distance_threshold": 0.19,
        "endpoints": ["/search", "/ask", "/sources"],
    }


@app.get("/search", response_model=ReponseSearch)
def rechercher(question: str, k: int = 4):
    """Recherche les passages les plus proches d'une question (sans LLM)."""
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="question vide")

    passages = chercher(question, k=k)
    return {
        "question": question,
        "passages": passages,
    }


@app.post("/ask", response_model=ReponseAsk)
def poser_question(payload: Question):
    """Pose une question et retourne réponse + citations (RAG complet)."""
    if not payload.question or not payload.question.strip():
        raise HTTPException(status_code=400, detail="question vide")

    try:
        resultat = repondre(payload.question, k=payload.k)
        return {
            "question": resultat["question"],
            "reponse": resultat["reponse"],
            "sources": resultat["sources"],
            "passages": resultat.get("passages"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération: {str(e)}")


@app.get("/sources")
def lister_sources():
    """Liste les documents indexés."""
    from src.query import _get_modele_et_collection
    try:
        _, collection = _get_modele_et_collection()
        count = collection.count()
        return {
            "total_passages": count,
            "note": "Utilisez /search pour interroger le corpus",
        }
    except Exception:
        return {
            "total_passages": 0,
            "note": "L'index n'est pas encore construit. Lancez 'python src/ingest_combined.py'.",
        }
