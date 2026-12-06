"""Indexation isolée des articles IEEE placés dans data/pdfs/ieee_*.pdf."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from rag.chunking import charger_documents, decouper
from rag.embeddings import charger_modele, encoder
from rag.vector_store import creer_collection, indexer
from src.config import PDFS


def main() -> int:
    with (RACINE / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)["ingest"]

    documents = charger_documents(PDFS, pattern="ieee_*.pdf", dataset="ieee")
    if not documents:
        raise FileNotFoundError(
            f"Aucun PDF IEEE textuel trouvé dans {PDFS} avec le motif ieee_*.pdf"
        )

    passages = decouper(
        documents,
        chunk_size=params["chunk_size"],
        chunk_overlap=params["chunk_overlap"],
    )
    modele = charger_modele(params["embedding_model"])
    vecteurs = encoder([passage.page_content for passage in passages], modele)

    collection = creer_collection(dataset="ieee", reinitialiser=True)
    indexer(collection, passages, vecteurs, id_prefix="ieee_")

    print(f"PDF IEEE chargés : {len({d.metadata['source'] for d in documents})}")
    print(f"Pages informatives : {len(documents)}")
    print(f"Passages indexés : {collection.count()}")
    print(f"Collection : {RACINE / 'models' / 'chroma_ieee'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
