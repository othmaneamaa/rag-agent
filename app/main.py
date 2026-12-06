"""API FastAPI pour l'agent RAG (question/réponse avec citations).

Endpoints :
  GET  /           - santé de l'API
  GET  /search     - recherche de passages (sans génération LLM)
  POST /ask        - pose une question, retourne réponse + citations
  GET  /sources    - liste les documents indexés

Datasets supportés : PIAF (French Wikipedia) + arXiv (scientific papers).
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.generate import repondre
from src.query import chercher

app = FastAPI(title="Agent de recherche documentaire (RAG)", version="2.0.0")


class Question(BaseModel):
    question: str
    k: int = 4
    dataset: str | None = None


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
        "datasets": ["IEEE PDFs", "PIAF (French Wikipedia)", "arXiv (Computer Science)"],
        "embedding_model": "intfloat/multilingual-e5-small",
        "distance_threshold": 0.19,
        "endpoints": ["/search", "/ask", "/sources"],
    }


@app.get("/search", response_model=ReponseSearch)
def rechercher(question: str, k: int = 4, dataset: str | None = None):
    """Recherche les passages les plus proches; dataset est facultatif."""
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="question vide")

    passages = chercher(question, k=k, dataset=dataset)
    return {
        "question": question,
        "passages": passages,
    }


@app.post("/ask", response_model=ReponseAsk)
def poser_question(payload: Question):
    """Répond avec citations; sans dataset, recherche dans tous les corpus."""
    if not payload.question or not payload.question.strip():
        raise HTTPException(status_code=400, detail="question vide")

    try:
        resultat = repondre(payload.question, k=payload.k, dataset=payload.dataset)
        return {
            "question": resultat["question"],
            "reponse": resultat["reponse"],
            "sources": resultat["sources"],
            "passages": resultat.get("passages"),
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la génération: {str(e)}",
        ) from e


@app.get("/sources")
def lister_sources():
    """Liste les documents indexés."""
    from rag.vector_store import creer_collection
    try:
        collection = creer_collection()
        count = collection.count()
        ieee_count = creer_collection(dataset="ieee").count()
        return {
            "total_passages": count,
            "ieee_passages": ieee_count,
            "note": "Utilisez /search pour interroger le corpus",
        }
    except Exception:
        return {
            "total_passages": 0,
            "note": "L'index n'est pas encore construit. Lancez 'python src/ingest_combined.py'.",
        }
