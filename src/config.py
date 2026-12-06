"""Configuration centrale du projet RAG (idem TP sentiment-app : un seul fichier de config)."""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data"
PDFS = DATA / "pdfs"
ARTICLES = DATA / "articles"
MODELS = RACINE / "models"
CHROMA = MODELS / "chroma"
CHROMA_IEEE = MODELS / "chroma_ieee"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1024))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K = int(os.getenv("TOP_K", 6))
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)

# LLM
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Dataset : piaf | arxiv | piaf+arxiv
DATASET_SOURCE = os.getenv("DATASET_SOURCE", "piaf+arxiv")
WIKIPEDIA_LANG = os.getenv("WIKIPEDIA_LANG", "fr")
WIKIPEDIA_NB_ARTICLES = int(os.getenv("WIKIPEDIA_NB_ARTICLES", 200))

# Seuil de distance pour le refus (PIAF multilingual-e5-small)
SEUIL_DISTANCE = float(os.getenv("SEUIL_DISTANCE", 0.19))

for d in (PDFS, ARTICLES, CHROMA, CHROMA_IEEE):
    d.mkdir(parents=True, exist_ok=True)
