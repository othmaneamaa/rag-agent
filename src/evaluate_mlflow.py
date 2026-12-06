"""Exécute l'évaluation RAG et journalise les métriques dans MLflow."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    with (RACINE / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    evaluate = params["evaluate"]
    top_k = args.top_k or evaluate["top_k"]
    threshold = args.threshold if args.threshold is not None else evaluate["threshold"]

    os.environ["SEUIL_DISTANCE"] = str(threshold)
    os.environ["TOP_K"] = str(top_k)
    os.environ["MLFLOW_TRACKING_URI"] = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{RACINE / 'mlflow.db'}"
    )

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("rag-agent")

    from src.evaluate_combined import main as evaluer

    with mlflow.start_run(run_name=f"rag-threshold-{threshold}") as run:
        mlflow.log_param("top_k", top_k)
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("embedding_model", "intfloat/multilingual-e5-small")

        objectif_atteint = evaluer()
        metrics_path = RACINE / "models" / "metrics_combined.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            for key in ("recall@1", "recall@3", "mrr@10", "arxiv_precision@3", "taux_refus"):
                if key in metrics:
                    mlflow.log_metric(key, float(metrics[key]))
            mlflow.log_artifact(str(metrics_path))

        mlflow.set_tag("status_objective", "accepted" if objectif_atteint else "rejected")
        print(f"MLflow run: {run.info.run_id}")

    return 0 if objectif_atteint else 1


if __name__ == "__main__":
    raise SystemExit(main())
