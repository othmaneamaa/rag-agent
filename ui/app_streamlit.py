"""Interface de démonstration du RAG (Streamlit) conforme à la fiche de cadrage.

PIAF Dataset: French Questions & Answers - Questions sur articles Wikipédia en français
arXiv Dataset: 5 papers scientifiques (Attention, BERT, RAG, LoRA, ResNet)
Usage : streamlit run ui/app_streamlit.py
"""
import json
from pathlib import Path
import sys

import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.config import PDFS, ARTICLES, MODELS, DATASET_SOURCE
from src.generate import repondre
from src.query import SEUIL_DISTANCE

st.set_page_config(
    page_title="Agent de recherche documentaire (RAG)",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Agent de recherche documentaire (RAG)")
st.caption(
    f"Datasets: {DATASET_SOURCE} | Embedding: intfloat/multilingual-e5-small | "
    f"Seuil distance cosinus: {SEUIL_DISTANCE}"
)

tab_question, tab_corpus, tab_eval = st.tabs(
    ["🔍 Poser une question", "📄 Corpus de documents", "📊 Évaluation & Métriques"]
)

with tab_question:
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_area(
            "Votre question :",
            value="Quand Antoine Lavoisier est-il né ?",
            height=100,
        )
    with col2:
        k = st.slider("Passages à récupérer (top-k)", min_value=1, max_value=10, value=4)
        st.caption(f"Seuil de distance cosinus : {SEUIL_DISTANCE}")

    if st.button("Lancer la recherche", type="primary"):
        if not question.strip():
            st.warning("Veuillez saisir une question.")
            st.stop()

        with st.spinner("Recherche des passages pertinents et génération de la réponse sourcée..."):
            resultat = repondre(question, k=k)

        st.subheader("💡 Réponse")
        st.markdown(resultat["reponse"])

        if resultat["sources"]:
            st.subheader("📌 Sources citées")
            for i, s in enumerate(resultat["sources"], 1):
                st.markdown(f"- **Source {i}** : `{s['source']}` — page {s['page']}")

            with st.expander("🔎 Voir les extraits consultés (avec distances cosinus)"):
                for i, p in enumerate(resultat.get("passages", []), 1):
                    ds = p.get("dataset", "?")
                    st.markdown(
                        f"**Passage {i}** — `{p['source']}` (page {p['page']}, "
                        f"dataset: `{ds}`, distance: `{p['distance']:.3f}`)"
                    )
                    st.text(p["texte"])
                    st.divider()
        else:
            st.info(
                f"Aucun passage sous le seuil de similarité ({SEUIL_DISTANCE}) : "
                "refus de réponse déterministe."
            )

with tab_corpus:
    st.subheader("Corpus indexé")
    st.write(f"Source configurée : **{DATASET_SOURCE}**")

    # PIAF
    piaf_json = RACINE / "data" / "piaf_paragraphes.json"
    if piaf_json.exists():
        paragraphes = json.loads(piaf_json.read_text(encoding="utf-8"))
        st.write(f"PIAF : **{len(paragraphes)} paragraphes** Wikipedia FR")

    # arXiv
    docs = sorted(list(PDFS.glob("*.pdf")) + list(ARTICLES.glob("*.txt")))
    if docs:
        st.write(f"arXiv : **{len(docs)} documents** scientifiques EN")
        for p in docs[:10]:
            st.markdown(f"- 📄 {p.name}")

with tab_eval:
    st.subheader("Métriques quantitatives")

    metrics_file = RACINE / "models" / "metrics_combined.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Recall@1 (PIAF)", f"{metrics.get('recall@1', 0)*100:.1f} %")
        with col2:
            st.metric("Recall@3 (PIAF)", f"{metrics.get('recall@3', 0)*100:.1f} %")
        with col3:
            st.metric("MRR@10 (PIAF)", f"{metrics.get('mrr@10', 0):.3f}")

        col4, col5, col6 = st.columns(3)
        with col4:
            st.metric("Precision@3 (arXiv)", f"{metrics.get('arxiv_precision@3', 0)*100:.1f} %")
        with col5:
            st.metric("Taux de refus", f"{metrics.get('taux_refus', 0)*100:.1f} %")
        with col6:
            st.metric("Seuil distance", f"{metrics.get('seuil', SEUIL_DISTANCE)}")
    else:
        metrics_piaf = RACINE / "models" / "metrics_piaf.json"
        if metrics_piaf.exists():
            metrics = json.loads(metrics_piaf.read_text(encoding="utf-8"))
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Recall@1 (PIAF)", f"{metrics.get('recall@1', 0)*100:.1f} %")
            with col2:
                st.metric("Recall@3 (PIAF)", f"{metrics.get('recall@3', 0)*100:.1f} %")
            with col3:
                st.metric("MRR@10 (PIAF)", f"{metrics.get('mrr@10', 0):.3f}")
        st.info("Lancez `python src/evaluate_combined.py` pour générer les métriques combinées.")
