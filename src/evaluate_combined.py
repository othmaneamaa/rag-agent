"""Évaluation combinée PIAF + arXiv.

- PIAF : Recall@1, Recall@3, MRR@10 (match par titre nettoyé)
- arXiv : Precision@3 (la source attendue est dans les 3 premiers résultats)
- Hors corpus : taux de refus (aucun passage sous le seuil)
"""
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


def charger_questions_piaf() -> list[dict]:
    """Charge data/train.csv pour PIAF (titre + question)."""
    chemin = RACINE / "data" / "train.csv"
    questions = []
    with chemin.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append({
                "question": row.get("question", ""),
                "title": nettoyer_html(row.get("title", "")),
                "dataset": "piaf",
            })
    return questions


def charger_questions_arxiv() -> list[dict]:
    """Charge data/questions_reference.csv pour arXiv (question + source_attendue)."""
    chemin = RACINE / "data" / "questions_reference.csv"
    questions: list[dict[str, str]] = []
    if not chemin.exists():
        return questions
    with chemin.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            src = row.get("source_attendue", "").strip()
            if not src:
                continue  # questions hors sujet sans source attendue
            questions.append({
                "question": row.get("question", ""),
                "source_attendue": src,
                "dataset": "arxiv",
            })
    return questions


def charger_questions_hors_corpus() -> list[dict]:
    """Charge data/questions_hors_corpus.csv pour le test de refus."""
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


def passage_match_piaf(passage: dict, title: str) -> bool:
    """Vérifie si le titre d'un passage correspond au titre de référence (PIAF)."""
    ref = title.strip().lower()
    if not ref:
        return False
    source = passage.get("source", "").strip().lower()
    return source == ref


def passage_match_arxiv(passage: dict, source_attendue: str) -> bool:
    """Vérifie si un passage arXiv correspond à la source attendue."""
    source = passage.get("source", "")
    if not source_attendue or not source:
        return False
    attendu = source_attendue.lower()
    source_l = source.lower()
    if attendu in source_l or source_l in attendu:
        return True
    # Comparaison par stem (sans extension)
    from pathlib import Path as _Path
    attendu_stem = _Path(attendu).stem.lower()
    source_stem = _Path(source_l).stem.lower()
    if attendu_stem and (attendu_stem in source_stem or source_stem in attendu_stem):
        return True
    return False


def main():
    print("=" * 60)
    print("Évaluation combinée PIAF + arXiv")
    print("=" * 60)
    print(f"Seuil de distance: {SEUIL_DISTANCE}")
    print()

    q_piaf = charger_questions_piaf()
    q_arxiv = charger_questions_arxiv()
    q_hors = charger_questions_hors_corpus()

    print(f"Questions PIAF (corpus):   {len(q_piaf)}")
    print(f"Questions arXiv (corpus):  {len(q_arxiv)}")
    print(f"Questions hors corpus:     {len(q_hors)}")
    print()

    # ---------------- PIAF ----------------
    if q_piaf:
        print("1. PIAF - Recall@1, Recall@3, MRR@10...")
        recalls_1 = recalls_3 = 0
        reciprocal_ranks = []

        for index, q in enumerate(q_piaf, 1):
            passages = chercher(q["question"], k=10, dataset="piaf")
            title = q.get("title", "")

            if any(passage_match_piaf(p, title) for p in passages[:1]):
                recalls_1 += 1
            if any(passage_match_piaf(p, title) for p in passages[:3]):
                recalls_3 += 1

            rr = 0.0
            for i, p in enumerate(passages, 1):
                if passage_match_piaf(p, title):
                    rr = 1.0 / i
                    break
            reciprocal_ranks.append(rr)
            if index % 250 == 0:
                print(f"   Progression PIAF: {index}/{len(q_piaf)} questions")

        n = len(q_piaf)
        recall_1 = recalls_1 / n if n else 0
        recall_3 = recalls_3 / n if n else 0
        mrr_10 = sum(reciprocal_ranks) / n if n else 0
        print(f"   Recall@1:  {recall_1*100:.1f}% ({recalls_1}/{n})")
        print(f"   Recall@3:  {recall_3*100:.1f}% ({recalls_3}/{n})")
        print(f"   MRR@10:    {mrr_10:.3f}")
    else:
        recall_1 = recall_3 = mrr_10 = 0.0
        print("1. PIAF - ignoré (aucune question)")

    # ---------------- arXiv ----------------
    if q_arxiv:
        print("\n2. arXiv - Precision@3 (source attendue dans le top 3)...")
        corrects = 0
        for q in q_arxiv:
            passages = chercher(q["question"], k=3, dataset="arxiv")
            if any(passage_match_arxiv(p, q["source_attendue"]) for p in passages):
                corrects += 1
        n = len(q_arxiv)
        n_arxiv = len(q_arxiv)
        print(f"   Precision@3: {corrects/n_arxiv*100:.1f}% ({corrects}/{n_arxiv})")
    else:
        corrects = 0
        n_arxiv = 0
        print("\n2. arXiv - ignoré (aucune question)")

    # ---------------- Hors corpus ----------------
    print("\n3. Refus hors corpus...")
    refus = 0
    acceptes = 0
    for q in q_hors:
        passages = chercher(q["question"], k=4)
        if not passages:
            refus += 1
        else:
            acceptes += 1
    n = len(q_hors)
    taux_refus = refus / n if n else 0
    print(f"   Taux de refus: {taux_refus*100:.1f}% ({refus}/{n})")
    print(f"   Acceptées:     {(1-taux_refus)*100:.1f}% ({acceptes}/{n})")

    # ---------------- Résumé ----------------
    print("\n" + "=" * 60)
    print("Résultats finaux")
    print("=" * 60)
    print(f"  PIAF  Recall@1:  {recall_1*100:.1f}% (objectif: ~67%)")
    print(f"  PIAF  Recall@3:  {recall_3*100:.1f}% (objectif: >= 80%)")
    print(f"  PIAF  MRR@10:    {mrr_10:.3f}")
    if q_arxiv:
        print(f"  arXiv Precision@3: {corrects/n_arxiv*100:.1f}% ({corrects}/{n_arxiv})")
    print(f"  Refus hors corpus: {taux_refus*100:.1f}%")
    print()

    resultats = {
        "seuil": SEUIL_DISTANCE,
        "modele_embedding": "intfloat/multilingual-e5-small",
        "dataset": "piaf+arxiv",
        "n_corpus_piaf": len(q_piaf),
        "n_corpus_arxiv": len(q_arxiv),
        "n_hors_corpus": len(q_hors),
        "recall@1": recall_1,
        "recall@3": recall_3,
        "mrr@10": mrr_10,
        "arxiv_precision@3": corrects / n_arxiv if n_arxiv else 0,
        "arxiv_corrects": corrects,
        "arxiv_total": n_arxiv,
        "taux_refus": taux_refus,
        "refus": refus,
        "acceptees": acceptes,
    }

    chemin_metrics = RACINE / "models" / "metrics_combined.json"
    chemin_metrics.parent.mkdir(parents=True, exist_ok=True)
    chemin_metrics.write_text(json.dumps(resultats, indent=2), encoding="utf-8")
    print(f"Métriques enregistrées dans: {chemin_metrics.relative_to(RACINE)}")
    print()

    if recall_3 >= 0.80:
        print(" Objectif Recall@3 PIAF (>= 80%) ATTEINT")
        return True
    else:
        print(f" Objectif Recall@3 PIAF (>= 80%) NON ATTEINT: {recall_3*100:.1f}%")
        return False


if __name__ == "__main__":
    main()
