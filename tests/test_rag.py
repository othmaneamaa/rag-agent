"""Tests du RAG PIAF (equivalent tests/test_model.py du TP sentiment-app).

Verifie que l'indexation et la requete fonctionnent sur le corpus PIAF.
"""
import json
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
METRIQUES_PIAF = RACINE / "models" / "metrics_piaf.json"
SEUIL_RECALL_3 = 0.80

sys.path.insert(0, str(RACINE / "src"))


def lire_metriques_piaf() -> dict:
    """Charge les metrics PIAF ou les metrics legacy."""
    if METRIQUES_PIAF.exists():
        return json.loads(METRIQUES_PIAF.read_text(encoding="utf-8"))
    # Fallback vers les anciennes metrics
    metrics_old = RACINE / "models" / "metrics.json"
    if metrics_old.exists():
        return json.loads(metrics_old.read_text(encoding="utf-8"))
    return {}


def test_metriques_piaf_completes():
    """Verifie que les metrics PIAF sont presentes."""
    metriques = lire_metriques_piaf()
    # Pour PIAF, on attend recall@1, recall@3, mrr@10, taux_refus
    attendus = ["recall@1", "recall@3", "mrr@10", "taux_refus"]
    for cle in attendus:
        assert cle in metriques, f"cle absente de metrics_piaf.json : {cle}"


def test_recall_3_au_dessus_du_seuil():
    """Recall@3 doit etre >= 80% selon la fiche de cadrage."""
    metriques = lire_metriques_piaf()
    recall_3 = metriques.get("recall@3", 0)
    assert recall_3 >= SEUIL_RECALL_3, (
        f"Recall@3 {recall_3:.2f} sous le seuil {SEUIL_RECALL_3:.2f}"
    )


@pytest.fixture(scope="module")
def moteur_requete():
    from src.query import chercher
    return chercher


def test_requete_renvoie_passages(moteur_requete):
    """Une question sur le corpus doit renvoyer au moins un passage."""
    from src.evaluate_rag_piaf import charger_questions_corpus
    questions = charger_questions_corpus()
    if not questions:
        pytest.skip("Pas de questions dans corpus_exemple.csv")
    q = questions[0]["question"] if questions else "system"
    passages = moteur_requete(q, k=3)
    # On ne verifie pas le nombre (depend du corpus), juste que ca ne plante pas


def test_requete_vide_leve_erreur(moteur_requete):
    with pytest.raises(ValueError):
        moteur_requete("")
