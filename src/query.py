"""Recherche les passages les plus proches d'une question (reutilise le code du premier essai RAG)."""
from pathlib import Path
import sys

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

# Seuil de distance cosinus : au-dela, le passage est considere comme hors sujet.
# Calibre sur le corpus PIAF multilingual-e5-small (threshold = 0.19 selon fiche de cadrage)
SEUIL_DISTANCE = 0.19

_MODELE = None
_COLLECTION = None


def _get_modele_et_collection():
    global _MODELE, _COLLECTION
    from rag.embeddings import charger_modele
    from rag.vector_store import creer_collection

    if _MODELE is None:
        _MODELE = charger_modele()
    if _COLLECTION is None:
        _COLLECTION = creer_collection()
    return _MODELE, _COLLECTION


def chercher(question: str, k: int = 4, dataset: str | None = None):
    """Retourne les k passages les plus proches de la question, filtres par le seuil.

    Si `dataset` est donne ("piaf" ou "arxiv"), ne cherche que dans ce dataset.
    """
    if not question or not question.strip():
        raise ValueError("question vide")

    from rag.embeddings import encoder
    from rag.vector_store import rechercher

    modele, collection = _get_modele_et_collection()
    vecteur = encoder([question], modele)[0]
    where = {"dataset": dataset} if dataset else None
    resultats = rechercher(collection, vecteur, k=k, where=where)

    passages = []
    for doc, meta, dist in zip(
        resultats["documents"][0],
        resultats["metadatas"][0],
        resultats["distances"][0],
    ):
        distance = float(dist)
        if distance > SEUIL_DISTANCE:
            continue
        passages.append({
            "texte": doc,
            "source": meta.get("source", "inconnu"),
            "page": meta.get("page", 0),
            "distance": distance,
            "dataset": meta.get("dataset", "inconnu"),
        })
    return passages


if __name__ == "__main__":
    import sys as _sys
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
