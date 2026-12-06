"""Generation des embeddings avec un modele local (gratuit)."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def charger_modele(model_name: str | None = None) -> SentenceTransformer:
    """Le modele est charge une seule fois par processus."""
    return SentenceTransformer(model_name or EMBEDDING_MODEL)


def encoder(textes, modele=None):
    """Encode une liste de textes en vecteurs normalises."""
    if modele is None:
        modele = charger_modele()
    return modele.encode(textes, normalize_embeddings=True, show_progress_bar=False)
