"""Interface de démonstration du RAG (Streamlit) conforme à la fiche de cadrage.

PIAF Dataset: French Questions & Answers - Questions sur articles Wikipédia en français
arXiv Dataset: 5 papers scientifiques (Attention, BERT, RAG, LoRA, ResNet)
Usage : streamlit run ui/app_streamlit.py
"""
import json
import sys
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.config import ARTICLES, DATASET_SOURCE, PDFS
from src.generate import repondre
from src.query import SEUIL_DISTANCE

st.set_page_config(
    page_title="Agent de recherche documentaire (RAG)",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Agent de recherche documentaire (RAG)")
st.caption(
    "La recherche sélectionne automatiquement les passages pertinents parmi "
    "tous les documents indexés (PDF IEEE, articles arXiv et PIAF)."
)

tab_question, tab_corpus, tab_eval = st.tabs(
    ["🔍 Poser une question", "📄 Corpus de documents", "📊 Évaluation & Métriques"]
)

with tab_question:
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_area(
            "Votre question :",
            value="What role does reachability analysis play in the SanDRA framework?",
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

    ieee_docs = sorted(PDFS.glob("ieee_*.pdf"))
    if ieee_docs:
        st.write(f"IEEE : **{len(ieee_docs)} PDF**")
        for p in ieee_docs:
            st.markdown(f"- 📄 {p.name}")

    arxiv_docs = sorted(
        [p for p in PDFS.glob("*.pdf") if not p.name.startswith("ieee_")]
        + list(ARTICLES.glob("*.txt"))
    )
    if arxiv_docs:
        st.write(f"arXiv : **{len(arxiv_docs)} documents** scientifiques EN")
        for p in arxiv_docs[:10]:
            st.markdown(f"- 📄 {p.name}")

with tab_eval:
    st.subheader("Métriques quantitatives")

    ieee_metrics_file = RACINE / "models" / "metrics_ieee.json"
    if ieee_metrics_file.exists():
        ieee_metrics = json.loads(ieee_metrics_file.read_text(encoding="utf-8"))
        st.metric(
            "IEEE Recall@3",
            f"{ieee_metrics.get('recall@3', 0) * 100:.1f} %",
            help=f"{ieee_metrics.get('hits_at_3', 0)}/{ieee_metrics.get('questions', 0)} questions de référence",
        )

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
