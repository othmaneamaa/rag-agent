"""Evaluation quantitative du RAG : Context Precision, Refus hors corpus."""
import csv
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.query import SEUIL_DISTANCE, chercher


def charger_questions():
    """Charge data/questions_reference.csv."""
    chemin = RACINE / "data" / "questions_reference.csv"
    with chemin.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def evaluer():
    questions = charger_questions()
    total = len(questions)
    dans_corpus = [q for q in questions if q["source_attendue"].strip()]
    hors_corpus = [q for q in questions if not q["source_attendue"].strip()]

    # Context Precision@3 : le bon document est-il dans le top 3 ?
    corrects = 0
    print(f"\nEvaluation de {len(dans_corpus)} questions dans le corpus (top-3)...")
    for i, q in enumerate(dans_corpus, 1):
        passages = chercher(q["question"], k=3)
        sources = [p["source"] for p in passages]
        attendu_stem = Path(q["source_attendue"]).stem.lower()
        succes = (q["source_attendue"] in sources) or any(
            attendu_stem in Path(s).stem.lower() or Path(s).stem.lower() in attendu_stem
            for s in sources
        )
        if succes:
            corrects += 1
            statut = "OK"
        else:
            statut = "KO"
        # Affiche un resume concis
        q_courte = q['question'][:60] + "..." if len(q['question']) > 60 else q['question']
        d_info = f" (dist: {min([p['distance'] for p in passages]):.3f})" if passages else " (aucun passage)"
        print(f"  [{statut}] Q{i:02d}: {q_courte}{d_info}")

    # Refus hors corpus : aucun passage ne doit passer le seuil
    refus = 0
    print(f"\nEvaluation de {len(hors_corpus)} questions hors corpus (refus attendu)...")
    for i, q in enumerate(hors_corpus, 1):
        passages = chercher(q["question"], k=4)
        if not passages:
            refus += 1
            statut = "REFUS (OK)"
            d_info = ""
        else:
            statut = f"ACCEPTE ({len(passages)} passages - KO)"
            d_info = f" (dist min: {min([p['distance'] for p in passages]):.3f})"
        q_courte = q['question'][:60] + "..." if len(q['question']) > 60 else q['question']
        print(f"  [{statut}] Q{i:02d}: {q_courte}{d_info}")

    precision = corrects / len(dans_corpus) * 100 if dans_corpus else 0
    taux_refus = refus / len(hors_corpus) * 100 if hors_corpus else 0

    print(f"Seuil de distance : {SEUIL_DISTANCE}")
    print(f"Questions dans le corpus : {len(dans_corpus)}")
    print(f"  Context Precision@3 : {corrects}/{len(dans_corpus)} = {precision:.1f} %")
    print(f"Questions hors corpus : {len(hors_corpus)}")
    print(f"  Taux de refus : {refus}/{len(hors_corpus)} = {taux_refus:.1f} %")
    print(f"Total : {total} questions")

    resultats = {
        "seuil": SEUIL_DISTANCE,
        "dans_corpus": len(dans_corpus),
        "corrects": corrects,
        "precision": precision,
        "hors_corpus": len(hors_corpus),
        "refus": refus,
        "taux_refus": taux_refus,
    }

    chemin_metrics = RACINE / "models" / "metrics.json"
    chemin_metrics.parent.mkdir(parents=True, exist_ok=True)
    chemin_metrics.write_text(json.dumps(resultats, indent=2), encoding="utf-8")
    print(f"Metriques enregistrees dans {chemin_metrics.relative_to(RACINE)}")

    return resultats


if __name__ == "__main__":
    evaluer()
