"""Promotion du meilleur seuil RAG selon les métriques évaluées."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[1]


def promouvoir() -> int:
    metrics_path = RACINE / "models" / "metrics_combined.json"
    if not metrics_path.exists():
        print("Erreur : lancez l'évaluation avant la promotion.")
        return 1

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    recall_3 = float(metrics.get("recall@3", 0))

    with (RACINE / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    threshold = float(params["promote"]["min_recall3"])

    if recall_3 < threshold:
        print(f"Refusé : Recall@3 {recall_3:.3f} < seuil {threshold:.3f}")
        return 1

    champion = {
        "name": "rag",
        "status": "champion",
        "recall@3": recall_3,
        "threshold_distance": metrics.get("seuil"),
        "embedding_model": metrics.get("modele_embedding"),
    }
    (RACINE / "models" / "champion.json").write_text(
        json.dumps(champion, indent=2),
        encoding="utf-8",
    )
    print(f"Promu : Recall@3 {recall_3:.3f} >= seuil {threshold:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(promouvoir())
