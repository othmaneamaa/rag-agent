"""Telechargement et preparation du dataset PIAF (French Questions & Answers).

Dataset source : Kaggle - Piaf (French Questions & Answers)
Lien : https://www.kaggle.com/datasets/thedevastator/unlock-the-power-of-reading-comprehension-with-p
Source : projet PIAF d'Etalab - questions humaines sur articles Wikipédia en français

Usage :
  python src/download_piaf.py

Remarque : Si le fichier train.csv est deja presente dans data/, elle sera utilisee.
Sinon, creer les fichiers de base pour tester le pipeline.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

DATA = RACINE / "data"
DATA.mkdir(parents=True, exist_ok=True)


def nettoyer_html(texte: str) -> str:
    """Retire le balisage HTML d'un texte."""
    nettoye = re.sub(r"<[^>]+>", " ", texte)
    nettoye = re.sub(r"\s+", " ", nettoye).strip()
    return nettoye


def extraire_paragraphes_uniques(questions: list[dict]) -> list[dict]:
    """Extrait les paragraphes uniques (761 distincts sur 191 sujets)."""
    vus = set()
    paragraphes = []
    for q in questions:
        ctx = q["context"].strip()
        if ctx not in vus:
            vus.add(ctx)
            paragraphes.append({
                "id": q["id"],
                "title": q["title"],
                "context": ctx,
                "question": q["question"],
                "answers": q["answers"],
            })
    return paragraphes


def preparer_corpus_exemple(paragraphes: list[dict], n_sujets: int = 10) -> list[dict]:
    """Prepare un echantillon de n_sujets sujets (1 par titre unique)."""
    titles_seen = set()
    echantillon = []
    for p in paragraphes:
        title = nettoyer_html(p["title"])
        if title not in titles_seen:
            titles_seen.add(title)
            echantillon.append(p)
            if len(echantillon) >= n_sujets:
                break
    return echantillon


def generer_questions_hors_corpus() -> list[dict]:
    """Genere 30 questions hors corpus (hors sujet Wikipdia)."""
    questions_hors = [
        "Quelle est la recette traditionnelle de la soupe a l'oignon francais ?",
        "Combien coute un vol commercial vers Mars en 2035 ?",
        "How to repair the mechanical clutch of a vintage motorcycle ?",
        "What are the opening hours of the city hall in downtown Paris ?",
        "Who won the world chess championship match in 1927 ?",
        "Comment cuisiner une pate a crepes normande ?",
        "Quels sont les symptomes du rhume des foins en mai ?",
        "Ou acheter des cables HDMI de qualite en Ile-de-France ?",
        "Quelle est la meilleure marque de machine a cafe super automatique ?",
        "Comment reparer une fuite d'eau sous un lavabo ?",
        "Quels sont les horaires d'ouverture de la bibliothque municipale ?",
        "Ou trouver les meilleures voiles en solde ?",
        "Comment initier un projet Open Source sur GitHub ?",
        "Quelle est la procedure pour obtenir un visa Schengen ?",
        "Comment declarer ses impots en ligne sur impots.gouv.fr ?",
        "Quels sont les meilleurs restaurants italiens a Lyon ?",
        "Comment nettoyer un climatiseur split de maniere DIY ?",
        "Quelle est la recette de la ratatouille provencale traditionnelle ?",
        "Ou se rendre pour voir les lavenderes en pleine floraison ?",
        "Comment choisir une bonne machine a laver en 2026 ?",
        "Quels sont les criteres pour obtenir une APL en France ?",
        "Comment creer une signature electronique qualifiee ?",
        "Quelle est la duree maximale d'un CDD en France ?",
        "Comment declarer une naissance en France ?",
        "Ou obtenir un passeport biometrique en province ?",
        "Quels sont les jours feries en France metropolitaine ?",
        "Comment faire une demande de logement social (HLM) ?",
        "Quelle est la procedure de divorce par consentement mutuel ?",
        "Comment obtenir une carte grise en ligne ?",
        "Ou trouver les horaires de trains SNCF en temps reel ?",
    ]
    return [{"question": q, "source_attendue": ""} for q in questions_hors]


def ecrire_csv(questions: list[dict], chemin: Path, has_source: bool = True):
    """Ecrit les questions dans un fichier CSV."""
    with chemin.open("w", encoding="utf-8", newline="") as f:
        if has_source:
            writer = csv.DictWriter(f, fieldnames=["question", "source_attendue"])
        else:
            writer = csv.DictWriter(f, fieldnames=["question"])
        writer.writeheader()
        writer.writerows(questions)


def preparer_dataset_local():
    """Prepare un dataset local minimal pour tester le pipeline."""
    print("Preparation du dataset local (mode test)...")

    # Creer corpus_exemple.csv avec les donnees de train.csv existantes
    chemin_train = DATA / "train.csv"
    if chemin_train.exists():
        print(f"  Utilisation de {chemin_train}")

        # Extraire les questions de train.csv
        questions_corpus = []
        with chemin_train.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                questions_corpus.append({
                    "question": row.get("question", ""),
                    "source_attendue": row.get("id", ""),
                })

        ecrire_csv(questions_corpus, DATA / "corpus_exemple.csv")
        print(f"  cree: data/corpus_exemple.csv ({len(questions_corpus)} questions)")

    else:
        # Generer un jeu de test minimal
        questions_corpus = [
            {"question": "Quand Antoine Lavoisier est-il ne ?", "source_attendue": "p140295218253473"},
            {"question": "Pour quelles recherches Einstein a-t-il reu le prix Nobel ?", "source_attendue": "p140295218253479"},
        ]
        ecrire_csv(questions_corpus, DATA / "corpus_exemple.csv")
        print(f"  cree: data/corpus_exemple.csv (questions exemple)")

    # Creer questions_hors_corpus.csv
    questions_hors = generer_questions_hors_corpus()
    ecrire_csv(questions_hors, DATA / "questions_hors_corpus.csv")
    print(f"  cree: data/questions_hors_corpus.csv ({len(questions_hors)} questions)")

    # Creer piaf_paragraphes.json minimal
    if chemin_train.exists():
        paragraphes = []
        with chemin_train.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                paragraphes.append({
                    "id": row.get("id", ""),
                    "title": row.get("title", ""),
                    "context": row.get("context", ""),
                    "question": row.get("question", ""),
                    "answers": row.get("answers", ""),
                })
    else:
        paragraphes = [
            {"id": "p140295218253473", "title": "Albert Einstein", "context": "Né en 1879, Albert Einstein est un physicien allemand, naturalisé suisse et américain.", "question": "Où est né Albert Einstein ?", "answers": "{'text': ['Stuttgart'], 'answer_start': [9]}"},
            {"id": "p140295218253479", "title": "Albert Einstein", "context": "Il reçoit le prix Nobel de physique en 1921 pour son explication de l'effet photoélectrique.", "question": "Pour quelles recherches Einstein a-t-il reçu le prix Nobel ?", "answers": "{'text': ['effet photoélectrique'], 'answer_start': [47]}"},
        ]

    chemin_json = DATA / "piaf_paragraphes.json"
    with chemin_json.open("w", encoding="utf-8") as f:
        json.dump(paragraphes, f, ensure_ascii=False, indent=2)
    print(f"  cree: data/piaf_paragraphes.json ({len(paragraphes)} paragraphes)")

    print("\nPreparation terminee !")
    print(f"  Total questions corpus: {len(questions_corpus) if 'questions_corpus' in dir() else len(questions_hors)}")
    print(f"  Questions hors corpus: {len(questions_hors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare le dataset PIAF")
    parser.add_argument("--local", action="store_true", help="Mode local (sans telechargement)")
    args = parser.parse_args()

    if args.local:
        preparer_dataset_local()
    else:
        print("=" * 60)
        print("Preparation du dataset PIAF (French Questions & Answers)")
        print("=" * 60)
        print("\nVeuillez d'abord extraire train.csv depuis:")
        print("https://www.kaggle.com/datasets/thedevastator/unlock-the-power-of-reading-comprehension-with-p")
        print("Ou utilisez: python src/download_piaf.py --local")
        preparer_dataset_local()
