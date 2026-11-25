"""Ingestion combinée : PIAF (Wikipedia FR) + arXiv (PDFs scientifiques EN).

Indexe les deux datasets dans la même collection ChromaDB avec un champ
« dataset » dans les métadonnées pour distinguer l'origine de chaque passage.

Usage :
    python src/ingest_combined.py
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from langchain_core.documents import Document

from rag.chunking import charger_tous_documents, decouper
from rag.embeddings import charger_modele, encoder
from rag.vector_store import creer_collection, indexer

DATA = RACINE / "data"


def ingest_piaf() -> list[Document]:
    """Ingestion du dataset PIAF (paragraphes Wikipedia FR, pas de chunking)."""
    print("=" * 60)
    print("1. Ingestion PIAF (French Wikipedia Q&A)")
    print("=" * 60)

    chemin_csv = DATA / "train.csv"
    if not chemin_csv.exists():
        print("   Fichier train.csv introuvable. PIAF ignore.")
        return []

    rows = []
    with chemin_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "id": row.get("id", "").strip(),
                "title": row.get("title", "").strip(),
                "context": row.get("context", "").strip(),
                "question": row.get("question", "").strip(),
                "answers": row.get("answers", "").strip(),
            })

    # Dédupliquer par contexte (761 paragraphes uniques)
    vus = set()
    paragraphes = []
    for row in rows:
        ctx = row["context"]
        if ctx not in vus:
            vus.add(ctx)
            paragraphes.append(row)

    print(f"   {len(rows)} lignes lues, {len(paragraphes)} paragraphes uniques")

    documents = []
    for p in paragraphes:
        titre = re.sub(r"<[^>]+>", " ", p["title"]).strip()
        titre = re.sub(r"\s+", " ", titre).strip()
        doc = Document(
            page_content=p["context"],
            metadata={
                "source": titre,
                "title": titre,
                "page": 1,
                "dataset": "piaf",
                "piaf_id": p["id"],
            }
        )
        documents.append(doc)

    print(f"   {len(documents)} documents PIAF préparés")
    return documents


def ingest_arxiv() -> list[Document]:
    """Ingestion du corpus arXiv (PDFs scientifiques EN, avec chunking)."""
    print("=" * 60)
    print("2. Ingestion arXiv (PDFs scientifiques)")
    print("=" * 60)

    documents = charger_tous_documents()
    print(f"   {len(documents)} pages/articles chargés")

    if not documents:
        print("   Aucun document arXiv trouvé. arXiv ignore.")
        return []

    passages = decouper(documents)
    # Marquer chaque passage arXiv avec dataset=arxiv
    for p in passages:
        if "dataset" not in p.metadata:
            p.metadata["dataset"] = "arxiv"

    print(f"   {len(passages)} passages créés (chunks)")
    return passages


def main():
    import os
    dataset_source = os.getenv("DATASET_SOURCE", "piaf+arxiv")
    print("=" * 60)
    print(f"Ingestion combinée - Source: {dataset_source}")
    print("=" * 60)

    all_documents = []

    if dataset_source in ("piaf", "piaf+arxiv"):
        docs_piaf = ingest_piaf()
        all_documents.extend(docs_piaf)

    if dataset_source in ("arxiv", "piaf+arxiv"):
        docs_arxiv = ingest_arxiv()
        all_documents.extend(docs_arxiv)

    if not all_documents:
        print("\nAucun document à indexer !")
        return

    print("\n" + "=" * 60)
    print("3. Génération des embeddings + Indexation ChromaDB")
    print("=" * 60)

    modele = charger_modele()
    textes = [p.page_content for p in all_documents]
    vecteurs = encoder(textes, modele)
    print(f"   {len(vecteurs)} embeddings générés")

    collection = creer_collection(reinitialiser=True)
    indexer(collection, all_documents, vecteurs)
    print(f"   {collection.count()} passages indexés au total")

    # Statistiques par dataset
    metadatas = collection.get()["metadatas"]
    datasets = Counter(m.get("dataset", "arxiv") for m in metadatas)
    print("\n   Répartition :")
    for ds, count in datasets.items():
        print(f"     - {ds}: {count} passages")

    print(f"\n✅ Indexation terminée : {collection.count()} passages dans ChromaDB")


if __name__ == "__main__":
    main()
