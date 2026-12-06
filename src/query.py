"""Recherche les passages les plus proches d'une question (reutilise le code du premier essai RAG)."""
import os
import sys
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

# Seuil de distance cosinus : au-dela, le passage est considere comme hors sujet.
# Calibre sur le corpus PIAF multilingual-e5-small (threshold = 0.19 selon fiche de cadrage)
SEUIL_DISTANCE = float(os.getenv("SEUIL_DISTANCE", "0.19"))
SEUIL_DISTANCE_IEEE = float(os.getenv("SEUIL_DISTANCE_IEEE", "0.19"))

_MODELE = None
_COLLECTIONS = {}


def _get_modele_et_collection(dataset: str | None = None):
    global _MODELE
    from rag.embeddings import charger_modele
    from rag.vector_store import creer_collection

    if _MODELE is None:
        _MODELE = charger_modele()
    if dataset not in _COLLECTIONS:
        _COLLECTIONS[dataset] = creer_collection(dataset=dataset)
    return _MODELE, _COLLECTIONS[dataset]


def chercher(question: str, k: int = 4, dataset: str | None = None):
    """Retourne les k passages les plus proches de la question, filtres par le seuil.

    Sans dataset explicite, cherche dans toutes les collections disponibles.
    """
    if not question or not question.strip():
        raise ValueError("question vide")

    from rag.embeddings import encoder
    from rag.vector_store import rechercher

    modele, collection = _get_modele_et_collection(dataset)
    vecteur = encoder([question], modele)[0]
    passages = []

    if dataset is None:
        collections: list[tuple[Any, dict[str, str] | None]] = [
            (collection, None),
            (_get_modele_et_collection("ieee")[1], None),
        ]
    else:
        where = {"dataset": dataset} if dataset != "ieee" else None
        collections = [(collection, where)]

    for collection, where in collections:
        if collection.count() == 0:
            continue
        resultats = rechercher(collection, vecteur, k=k, where=where)
        for doc, meta, dist in zip(
            resultats["documents"][0],
            resultats["metadatas"][0],
            resultats["distances"][0],
            strict=False,
        ):
            distance = float(dist)
            corpus = meta.get("dataset", "inconnu")
            seuil = SEUIL_DISTANCE_IEEE if corpus == "ieee" else SEUIL_DISTANCE
            if distance > seuil:
                continue
            passages.append({
                "texte": doc,
                "source": meta.get("source", "inconnu"),
                "page": meta.get("page", 0),
                "distance": distance,
                "dataset": corpus,
            })

    passages.sort(key=lambda passage: passage["distance"])
    return passages[:k]


if __name__ == "__main__":
    import sys as _sys
    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(_sys.argv[1:]) or "Qu'est-ce que le machine learning ?"
    print(f"Question : {question}\n")
    passages = chercher(question)
    if not passages:
        print(f"Aucun passage sous le seuil de {SEUIL_DISTANCE}.")
    else:
        for i, p in enumerate(passages, 1):
            print(f"[{i}] {p['source']} (page {p['page']}, distance {p['distance']:.3f})")
            print(f"    {p['texte'][:200]}...")
            print()
