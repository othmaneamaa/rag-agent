"""Ingestion combinée : PIAF (Wikipedia FR) + arXiv (PDFs scientifiques EN).

Indexe les deux datasets dans la même collection ChromaDB avec un champ
« dataset » dans les métadonnées pour distinguer l'origine de chaque passage.

Usage :
    python src/ingest_combined.py
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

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


def ingest_arxiv(chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Ingestion du corpus arXiv (PDFs scientifiques EN, avec chunking)."""
    print("=" * 60)
    print("2. Ingestion arXiv (PDFs scientifiques)")
    print("=" * 60)

    documents = [
        document
        for document in charger_tous_documents()
        if not document.metadata.get("source", "").startswith("ieee_")
    ]
    print(f"   {len(documents)} pages/articles chargés")

    if not documents:
        print("   Aucun document arXiv trouvé. arXiv ignore.")
        return []

    passages = decouper(documents, chunk_size, chunk_overlap)
    # Marquer chaque passage arXiv avec dataset=arxiv
    for p in passages:
        if "dataset" not in p.metadata:
            p.metadata["dataset"] = "arxiv"

    print(f"   {len(passages)} passages créés (chunks)")
    return passages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--embedding-model", default=None)
    args = parser.parse_args()

    with (RACINE / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    ingest = params["ingest"]

    args.source = args.source or ingest["source"]
    args.chunk_size = args.chunk_size or ingest["chunk_size"]
    args.chunk_overlap = args.chunk_overlap if args.chunk_overlap is not None else ingest["chunk_overlap"]
    args.embedding_model = args.embedding_model or ingest["embedding_model"]

    import os
    dataset_source = os.getenv("DATASET_SOURCE", args.source)
    print("=" * 60)
    print(f"Ingestion combinée - Source: {dataset_source}")
    print("=" * 60)

    all_documents = []

    if dataset_source in ("piaf", "piaf+arxiv"):
        docs_piaf = ingest_piaf()
        all_documents.extend(docs_piaf)

    if dataset_source in ("arxiv", "piaf+arxiv"):
        docs_arxiv = ingest_arxiv(args.chunk_size, args.chunk_overlap)
        all_documents.extend(docs_arxiv)

    if not all_documents:
        print("\nAucun document à indexer !")
        return

    print("\n" + "=" * 60)
    print("3. Génération des embeddings + Indexation ChromaDB")
    print("=" * 60)

    modele = charger_modele(args.embedding_model)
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
