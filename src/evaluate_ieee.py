"""Évalue le rappel des questions de référence sur les seuls PDF IEEE."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

def main() -> int:
    import yaml

    with (RACINE / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    os.environ["SEUIL_DISTANCE_IEEE"] = str(params["evaluate"]["ieee_threshold"])

    from src.query import SEUIL_DISTANCE_IEEE, chercher

    questions_path = RACINE / "data" / "questions_ieee.csv"
    with questions_path.open(encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    if not questions:
        raise ValueError(f"Aucune question dans {questions_path}")

    corrects = 0
    for question in questions:
        passages = chercher(question["question"], k=3, dataset="ieee")
        hit = any(
            passage["source"] == question["source_attendue"]
            for passage in passages
        )
        corrects += int(hit)
        status = "OK" if hit else "MISS"
        print(f"[{status}] {question['question']}")
        if passages:
            best = passages[0]
            print(f"      {best['source']} (distance {best['distance']:.3f})")

    recall_at_3 = corrects / len(questions)
    metrics = {
        "dataset": "ieee",
        "questions": len(questions),
        "hits_at_3": corrects,
        "recall@3": recall_at_3,
        "threshold": SEUIL_DISTANCE_IEEE,
    }
    metrics_path = RACINE / "models" / "metrics_ieee.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"IEEE Recall@3: {corrects}/{len(questions)} ({recall_at_3:.1%})")
    print(f"Métriques enregistrées : {metrics_path.relative_to(RACINE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
