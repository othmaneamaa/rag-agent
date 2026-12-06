# Rapport MLOps - Agent RAG

## Pipeline reproductible

Le pipeline DVC contient deux étapes :

1. `ingest` : chargement PIAF/arXiv, découpage, embeddings et index ChromaDB.
2. `evaluate` : Recall@1, Recall@3, MRR@10, Precision@3 arXiv et taux de refus.

Les paramètres sont centralisés dans `params.yaml`. DVC relance uniquement les étapes dont les dépendances ou paramètres ont changé.

## Suivi des expériences

MLflow journalise le modèle d'embedding, le `top_k`, le seuil de distance et les métriques RAG dans l'expérience `rag-agent`.

## Promotion

Une configuration est promue lorsque `Recall@3 >= 0.80`. Le résultat est enregistré dans `models/champion.json`.

## Résultats observés

- Recall@1 PIAF : 76.7 % (2943/3835)
- Recall@3 PIAF : 82.7 % (3171/3835)
- MRR@10 PIAF : 0.800
- Precision@3 arXiv : 100.0 % (15/15)
- Taux de refus hors corpus : 63.3 % (19/30)
- Objectif Recall@3 PIAF >= 80 % : atteint

## Différences avec sentiment-app

Le pipeline ne construit pas un classificateur sklearn. Il construit un index vectoriel ChromaDB et évalue la qualité de récupération. DVC remplace donc le pipeline `prepare/train` du TP par `ingest/evaluate`, sans copier artificiellement l'entraînement du sentiment.
