"""Vérifie la cohérence des fichiers de pipeline MLOps du TP."""
import csv
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[1]


def test_dvc_yaml():
    with (RACINE / "dvc.yaml").open(encoding="utf-8") as f:
        dvc = yaml.safe_load(f)
    assert "ingest" in dvc["stages"]
    assert "ingest_ieee" in dvc["stages"]
    assert "evaluate" in dvc["stages"]
    assert "evaluate_ieee" in dvc["stages"]


def test_params_yaml():
    with (RACINE / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    assert "ingest" in params
    assert "evaluate" in params
    assert "ieee_threshold" in params["evaluate"]
    assert "promote" in params


def test_mlproject():
    with (RACINE / "MLproject").open(encoding="utf-8") as f:
        mlproject = yaml.safe_load(f)
    assert "ingest" in mlproject["entry_points"]
    assert "evaluate" in mlproject["entry_points"]
    assert "ingest-ieee" in mlproject["entry_points"]
    assert "evaluate-ieee" in mlproject["entry_points"]


def test_python_env():
    with (RACINE / "python_env.yaml").open(encoding="utf-8") as f:
        env = yaml.safe_load(f)
    assert "dependencies" in env


def test_ieee_questions_reference_existing_pdfs():
    questions_path = RACINE / "data" / "questions_ieee.csv"
    assert questions_path.is_file()
    with questions_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 3
    for row in rows:
        assert (RACINE / "data" / "pdfs" / row["source_attendue"]).is_file()
