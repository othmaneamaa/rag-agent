"""Base vectorielle ChromaDB persistante."""
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

try:
    import chromadb.telemetry.posthog.posthog as _ph
    if hasattr(_ph, "Posthog"):
        _ph.Posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass

import chromadb
from chromadb.config import Settings

from src.config import CHROMA

COLLECTION = "documents"


def creer_collection(reinitialiser: bool = False):
    """Cree (ou recupere) une collection persistante.

    Si reinitialiser=True, supprime la collection existante pour eviter
    les conflits d'identifiants lors d'une re-indexation.
    """
    client = chromadb.PersistentClient(
        path=str(CHROMA),
        settings=Settings(anonymized_telemetry=False),
    )
    if reinitialiser:
        try:
            client.delete_collection(name=COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def indexer(collection, passages, embeddings, taille_lot: int = 500):
    """Ajoute les passages et leurs vecteurs a la collection par lots."""
    if not passages:
        raise ValueError("aucun passage a indexer")

    total = len(passages)
    for debut in range(0, total, taille_lot):
        fin = min(debut + taille_lot, total)
        lot_passages = passages[debut:fin]
        lot_embeddings = embeddings[debut:fin]
        collection.upsert(
            ids=[f"p{i}" for i in range(debut, fin)],
            documents=[p.page_content for p in lot_passages],
            metadatas=[
                {
                    "source": p.metadata.get("source", "inconnu"),
                    "page": p.metadata.get("page", 0),
                    "dataset": p.metadata.get("dataset", "inconnu"),
                    "piaf_id": p.metadata.get("piaf_id", ""),
                }
                for p in lot_passages
            ],
            embeddings=lot_embeddings.tolist(),
        )


def rechercher(collection, vecteur, k=4, where: dict | None = None):
    """Retourne les k passages les plus proches du vecteur.

    Si `where` est fourni, filtre les metadonnees ChromaDB (ex: {"dataset": "piaf"}).
    """
    kwargs = dict(
        query_embeddings=[vecteur.tolist()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where
    return collection.query(**kwargs)
