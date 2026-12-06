"""Ingestion : charge, decoupe et indexe tous les documents du dossier data/."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from rag.chunking import charger_tous_documents, decouper
from rag.embeddings import charger_modele, encoder
from rag.vector_store import creer_collection, indexer


def main():
    print("1. Chargement des documents...")
    documents = charger_tous_documents()
    print(f"   {len(documents)} document(s)/page(s) charge(s)")

    if not documents:
        print("Aucun document trouve dans data/articles/ ni dans data/pdfs/.")
        print("   Executez 'python src/download_data.py' pour recuperer les articles de recherche QASPER.")
        print("   Ou placez vos fichiers PDF dans data/pdfs/.")
        return

    print("2. Decoupage en passages...")
    passages = decouper(documents)
    print(f"   {len(passages)} passages crees")

    print("3. Generation des embeddings...")
    modele = charger_modele()
    textes = [p.page_content for p in passages]
    vecteurs = encoder(textes, modele)
    print(f"   {len(vecteurs)} vecteurs generes")

    print("4. Indexation dans ChromaDB...")
    collection = creer_collection(reinitialiser=True)
    indexer(collection, passages, vecteurs)
    print(f"   {collection.count()} passages indexes au total")


if __name__ == "__main__":
    main()
