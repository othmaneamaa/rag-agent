"""Tests d'environnement du projet RAG (idem tests/test_environment.py du TP)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_requirements_existe():
    assert (ROOT / "requirements.txt").is_file(), "requirements.txt absent"


def test_gitignore_existe():
    assert (ROOT / ".gitignore").is_file(), ".gitignore absent"


def test_dossiers_requis():
    for d in ["data", "models", "app", "ui", "tests", "scripts", "rag"]:
        assert (ROOT / d).is_dir(), f"dossier manquant : {d}/"


def test_fichiers_requis():
    for f in ["README.md", "requirements.txt", ".gitignore", "pytest.ini"]:
        assert (ROOT / f).is_file(), f"fichier manquant : {f}"


def test_gitignore_contient_modele():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "models/" in gi, ".gitignore doit exclure models/"


def test_gitignore_contient_venv():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in gi, ".gitignore doit exclure .venv/"


def test_gitignore_contient_env():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gi, ".gitignore doit exclure .env"


def test_gitignore_contient_mlruns():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "mlruns/" in gi, ".gitignore doit exclure mlruns/"
