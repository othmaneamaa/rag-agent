"""Genere une reponse ancree dans les passages recupères (RAG complet avec citations)."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))


def _generer(*args, **kwargs):
    from rag.llm import generer
    return generer(*args, **kwargs)


def _chercher(*args, **kwargs):
    from src.query import chercher
    return chercher(*args, **kwargs)


PROMPT = """Tu es un assistant documentaire. Réponds à la question en te basant
UNIQUEMENT sur les extraits fournis ci-dessous.

Si l'information exacte n'est pas présente, mais qu'un extrait contient une information
proche ou liée, donne cette information en précisant clairement ce que le texte dit
et ce qu'il ne dit pas. Ne jamais inventer.

Pour chaque affirmation, cite la source entre crochets au format [source, page].

Extraits :
{extraits}

Question : {question}

Réponse :"""


def formater_extraits(passages):
    lignes = []
    for i, p in enumerate(passages, 1):
        lignes.append(
            f"[Extrait {i}] ({p['source']}, page {p['page']})\n{p['texte']}"
        )
    return "\n\n".join(lignes)


def repondre(question: str, k: int = 4, dataset: str | None = None):
    if not question or not question.strip():
        raise ValueError("question vide")

    passages = _chercher(question, k=k, dataset=dataset)
    if not passages:
        return {
            "question": question,
            "reponse": "Aucun document pertinent trouvé dans les corpus indexés.",
            "sources": [],
            "passages": [],
        }

    prompt = PROMPT.format(
        extraits=formater_extraits(passages),
        question=question,
    )
    reponse = _generer(prompt)

    sources = sorted({(p["source"], p["page"]) for p in passages})
    return {
        "question": question,
        "reponse": reponse,
        "sources": [{"source": s, "page": p} for s, p in sources],
        "passages": passages,
    }


if __name__ == "__main__":
    import argparse
    import sys as _sys
    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ieee", "piaf", "arxiv"])
    parser.add_argument("question", nargs="*", default=["Qu'est-ce que le RAG ?"])
    args = parser.parse_args()
    question = " ".join(args.question)
    resultat = repondre(question, dataset=args.dataset)
    print(f"Question : {resultat['question']}\n")
    print("Reponse :")
    print(resultat["reponse"].replace("\u202f", " ").replace("\u00a0", " "))
    print()
    print("Sources :")
    for i, s in enumerate(resultat["sources"], 1):
        print(f"  [{i}] {s['source']} — page {s['page']}")
