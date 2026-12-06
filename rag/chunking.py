"""Chargement des PDF et des articles texte, decoupage en passages."""
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import ARTICLES, CHUNK_OVERLAP, CHUNK_SIZE, PDFS

# Marqueurs de pages non informatives (pages de garde, remerciements, liens, etc.)
MOTS_INUTILES = [
    "sommaire",
    "table des matieres",
    "remerciements",
    "suivez-nous",
    "suivez nous",
    "linkedin",
    "bibliographie",
    "page de garde",
    "copyright",
    "tous droits reserves",
]

# En dessous de ce nombre de caracteres, la page est consideree comme vide ou non informative
LONGUEUR_MINIMALE = 100


def page_utile(texte: str) -> bool:
    """Renvoie False si la page est manifestement non informative."""
    texte_bas = texte.lower().strip()
    if len(texte_bas) < LONGUEUR_MINIMALE:
        return False
    for mot in MOTS_INUTILES:
        if mot in texte_bas:
            return False
    return True


def charger_documents(
    dossier: Path = PDFS,
    pattern: str = "*.pdf",
    dataset: str | None = None,
):
    """Charge tous les PDF d'un dossier en documents LangChain, en ignorant les pages non informatives."""
    documents: list[Document] = []
    if not dossier.exists():
        return documents
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError:
        print("   AVERTISSEMENT : 'pypdf' n'est pas installe. Lancez 'pip install pypdf'.")
        return documents

    pages_ignorees = 0
    for pdf in sorted(dossier.glob(pattern)):
        try:
            loader = PyPDFLoader(str(pdf))
            for page in loader.load():
                texte = re.sub(r"\s+", " ", page.page_content).strip()
                if not page_utile(texte):
                    pages_ignorees += 1
                    continue
                page.page_content = texte
                page.metadata["source"] = pdf.name
                page.metadata["page"] = page.metadata.get("page", 0) + 1
                if dataset is not None:
                    page.metadata["dataset"] = dataset
                documents.append(page)
        except Exception as e:
            print(f"   Erreur lors de la lecture du PDF {pdf.name} : {e}")
    if pages_ignorees:
        print(f"   {pages_ignorees} page(s) ignoree(s) (garde, remerciements, liens…)")
    return documents


def charger_articles(dossier: Path = ARTICLES):
    """Charge tous les articles texte (.txt) d'un dossier en documents LangChain."""
    documents: list[Document] = []
    if not dossier.exists():
        return documents
    articles_ignores = 0
    for txt in sorted(dossier.glob("*.txt")):
        try:
            contenu = txt.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            contenu = txt.read_text(encoding="latin-1", errors="ignore")
        texte = re.sub(r"\s+", " ", contenu).strip()
        if len(texte) < LONGUEUR_MINIMALE:
            articles_ignores += 1
            continue
        documents.append(
            Document(
                page_content=texte,
                metadata={"source": txt.name, "page": 1},
            )
        )
    if articles_ignores:
        print(f"   {articles_ignores} article(s) ignore(s) (< {LONGUEUR_MINIMALE} caracteres)")
    return documents


def charger_tous_documents(dossier_pdfs: Path = PDFS, dossier_articles: Path = ARTICLES):
    """Charge l'ensemble des documents heterogenes (PDF prioritaire, ou articles texte)."""
    documents = []
    # Si des PDF sont presents dans data/pdfs/ (corpus officiel de la fiche de cadrage)
    if dossier_pdfs.exists() and any(dossier_pdfs.glob("*.pdf")):
        documents.extend(charger_documents(dossier_pdfs))
    # Repli sur les articles texte si aucun PDF charge
    if not documents and dossier_articles.exists() and any(dossier_articles.glob("*.txt")):
        documents.extend(charger_articles(dossier_articles))
    return documents


def decouper(documents, chunk_size: int | None = None, chunk_overlap: int | None = None):
    """Decoupe les documents en passages de taille fixe avec chevauchement."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or CHUNK_SIZE,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(documents)
