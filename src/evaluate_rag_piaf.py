"""Evaluation quantitative du RAG sur PIAF : Recall@1, Recall@3, MRR@10, Refus."""
import csv
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.query import SEUIL_DISTANCE, chercher


def nettoyer_html(texte: str) -> str:
    """Retire le balisage HTML d'un titre (ex: <i>, <span>, <abbr>)."""
    nettoye = re.sub(r"<[^>]+>", " ", texte)
    nettoye = re.sub(r"\s+", " ", nettoye).strip()
    return nettoye


def charger_questions_corpus() -> list[dict]:
    """Charge data/train.csv pour PIAF (toujours la source complete avec titres)."""
    chemin = RACINE / "data" / "train.csv"

    questions = []
    with chemin.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append({
                "question": row.get("question", ""),
                "title": nettoyer_html(row.get("title", "")),
            })
    return questions


def charger_questions_hors_corpus() -> list[dict]:
    """Charge data/questions_hors_corpus.csv."""
    chemin = RACINE / "data" / "questions_hors_corpus.csv"
    questions = []
    if chemin.exists():
        with chemin.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                questions.append({
                    "question": row.get("question", ""),
                })
    return questions


def calculer_rappel(passages: list[dict], title: str, k: int) -> bool:
    """Verifie si le bon passage (par titre) est dans les k premiers resultats."""
    ref = title.strip().lower()
    if not ref:
        return False
    for p in passages[:k]:
        source_relevee = p.get("source", "").strip().lower()
        if source_relevee == ref:
            return True
    return False


def calculer_reciprocal_rank(passages: list[dict], title: str) -> float:
    """Calcule le reciprocal rank du bon passage (0 si non trouve)."""
    ref = title.strip().lower()
    if not ref:
        return 0.0
    for i, p in enumerate(passages, 1):
        source_relevee = p.get("source", "").strip().lower()
        if source_relevee == ref:
            return 1.0 / i
    return 0.0


def evaluer_piaf():
    """Evalue le RAG sur le dataset PIAF."""
    print("=" * 60)
    print("Evaluation RAG sur dataset PIAF")
    print("=" * 60)
    print(f"Seuil de distance: {SEUIL_DISTANCE}")
    print(f"Modele d'embedding: intfloat/multilingual-e5-small")
    print()

    questions_corpus = charger_questions_corpus()
    questions_hors = charger_questions_hors_corpus()

    total = len(questions_corpus) + len(questions_hors)
    print(f"Questions dans le corpus: {len(questions_corpus)}")
    print(f"Questions hors corpus: {len(questions_hors)}")
    print(f"Total: {total} questions")
    print()

    print("1. Recall@1, Recall@3, MRR@10 sur corpus...")
    recalls_1 = 0
    recalls_3 = 0
    reciprocal_ranks = []

    for i, q in enumerate(questions_corpus, 1):
        passages = chercher(q["question"], k=10)
        title = q.get("title", "")

        if calculer_rappel(passages, title, k=1):
            recalls_1 += 1
        if calculer_rappel(passages, title, k=3):
            recalls_3 += 1

        rr = calculer_reciprocal_rank(passages, title)
        reciprocal_ranks.append(rr)

        q_courte = q['question'][:50] + "..." if len(q['question']) > 50 else q['question']
        status = "OK" if calculer_rappel(passages, title, k=3) else "KO"
        print(f"  [{status}] Q{i:02d}: {q_courte}")

    n_corpus = len(questions_corpus)
    recall_1 = recalls_1 / n_corpus if n_corpus > 0 else 0
    recall_3 = recalls_3 / n_corpus if n_corpus > 0 else 0
    mrr_10 = sum(reciprocal_ranks) / n_corpus if n_corpus > 0 else 0

    print(f"\n  Recall@1:  {recalls_1}/{n_corpus} = {recall_1*100:.1f}%")
    print(f"  Recall@3:  {recalls_3}/{n_corpus} = {recall_3*100:.1f}%")
    print(f"  MRR@10:    {mrr_10:.3f}")
    print()

    print("2. Taux de refus sur questions hors corpus...")
    refus = 0
    acceptes = 0

    for i, q in enumerate(questions_hors, 1):
        passages = chercher(q["question"], k=4)
        if not passages:
            refus += 1
            statut = "REFUS"
        else:
            acceptes += 1
            statut = f"ACCEPT ({len(passages)} passages)"

        q_courte = q['question'][:50] + "..." if len(q['question']) > 50 else q['question']
        print(f"  [{statut}] Q{i:02d}: {q_courte}")

    n_hors = len(questions_hors)
    taux_refus = refus / n_hors if n_hors > 0 else 0

    print(f"\n  Refus:    {refus}/{n_hors} = {taux_refus*100:.1f}%")
    print(f"  Acceptees: {acceptes}/{n_hors} = {(1-taux_refus)*100:.1f}%")
    print()

    print("=" * 60)
    print("Resultats finaux")
    print("=" * 60)
    print(f"  Recall@1:  {recall_1*100:.1f}% (objectif: ~67%)")
    print(f"  Recall@3:  {recall_3*100:.1f}% (objectif: >= 80%)")
    print(f"  MRR@10:    {mrr_10:.3f}")
    print(f"  Refus:     {taux_refus*100:.1f}%")
    print()

    resultats = {
        "seuil": SEUIL_DISTANCE,
        "modele_embedding": "intfloat/multilingual-e5-small",
        "n_corpus": n_corpus,
        "n_hors_corpus": n_hors,
        "recall@1": recall_1,
        "recall@3": recall_3,
        "mrr@10": mrr_10,
        "taux_refus": taux_refus,
        "refus": refus,
        "acceptees": acceptes,
    }

    chemin_metrics = RACINE / "models" / "metrics_piaf.json"
    chemin_metrics.parent.mkdir(parents=True, exist_ok=True)
    chemin_metrics.write_text(json.dumps(resultats, indent=2), encoding="utf-8")
    print(f"Metriques enregistrees dans: {chemin_metrics.relative_to(RACINE)}")
    print()

    if recall_3 >= 0.80:
        print(" Objectif Recall@3 (>= 80%) ATTEINT")
        return True
    else:
        print(f" Objectif Recall@3 (>= 80%) NON ATTEINT: {recall_3*100:.1f}%")
        return False


if __name__ == "__main__":
    evaluer_piaf()
