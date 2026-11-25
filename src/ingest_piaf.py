"""Ingestion PIAF : charge et indexe les paragraphes du dataset PIAF.

PIAF (French Questions & Answers) dataset:
- 761 paragraphes uniques sur 191 sujets Wikipédia
- Format: train.csv avec colonnes id, title, context, question, answers
- Contexte: paragraphes courts (500-996 caractères), pas besoin de découpage

Usage:
  python src/ingest_piaf.py
"""
import csv
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from rag.embeddings import charger_modele, encoder
from rag.vector_store import creer_collection, indexer

DATA = RACINE / "data"


def charger_piaf_csv() -> list[dict]:
    """Charge le fichier train.csv de PIAF avec gestion des quotes."""
    chemin = DATA / "train.csv"
    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier train.csv introuvable: {chemin}\n"
            f"Extrayez train.csv depuis archive.zip dans le dossier data/"
        )

    rows = []
    with chemin.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "id": row.get("id", "").strip(),
                "title": row.get("title", "").strip(),
                "context": row.get("context", "").strip(),
                "question": row.get("question", "").strip(),
                "answers": row.get("answers", "").strip(),
            })
    return rows


def extraire_paragraphes_uniques(rows: list[dict]) -> list[dict]:
    """Extrait les paragraphes uniques (761 distincts sur 191 sujets)."""
    vus = set()
    paragraphes = []
    for row in rows:
        ctx = row["context"]
        if ctx not in vus:
            vus.add(ctx)
            paragraphes.append(row)
    return paragraphes


def creer_documents_passages(paragraphes: list[dict]) -> list:
    """Crée des documents LangChain à partir des paragraphes PIAF."""
    from langchain_core.documents import Document

    documents = []
    for p in paragraphes:
        titre = re.sub(r"<[^>]+>", " ", p["title"]).strip()
        titre = re.sub(r"\s+", " ", titre).strip()

        doc = Document(
            page_content=p["context"],
            metadata={
                "source": titre,  # Utiliser le titre comme identifiant de source
                "title": titre,
                "page": 1,
                "piaf_id": p["id"],
            }
        )
        documents.append(doc)
    return documents


def main():
    print("1. Chargement du fichier train.csv...")
    rows = charger_piaf_csv()
    print(f"   {len(rows)} lignes chargees")

    print("\n2. Extraction des paragraphes uniques...")
    paragraphes = extraire_paragraphes_uniques(rows)
    print(f"   {len(paragraphes)} paragraphes uniques")

    print("\n3. Creation des documents LangChain...")
    documents = creer_documents_passages(paragraphes)
    print(f"   {len(documents)} documents crees")

    print("\n4. Indexation dans ChromaDB...")
    modele = charger_modele()
    textes = [p.page_content for p in documents]
    vecteurs = encoder(textes, modele)
    print(f"   {len(vecteurs)} embeddings generes")

    collection = creer_collection(reinitialiser=True)
    indexer(collection, documents, vecteurs)
    print(f"   {collection.count()} passages indexes")

    # Sauvegarder JSON pour reference
    chemin_json = DATA / "piaf_paragraphes.json"
    with chemin_json.open("w", encoding="utf-8") as f:
        json.dump(paragraphes, f, ensure_ascii=False, indent=2)
    print(f"\n   Fichier JSON enregistre: {chemin_json.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
