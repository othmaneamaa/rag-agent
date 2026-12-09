"""Interface de démonstration du RAG (Streamlit) conforme à la fiche de cadrage.

PIAF Dataset: French Questions & Answers - Questions sur articles Wikipédia en français
arXiv Dataset: 5 papers scientifiques (Attention, BERT, RAG, LoRA, ResNet)
IEEE : PDF d'articles IEEE indexés dans une collection séparée
Usage : streamlit run ui/app_streamlit.py
"""
import csv
import html
import json
import sys
import time
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.config import ARTICLES, DATASET_SOURCE, EMBEDDING_MODEL, PDFS
from src.generate import repondre
from src.query import SEUIL_DISTANCE

STYLE = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")

# Choix du corpus : libellé affiché -> valeur passée à repondre(dataset=...)
CORPUS = {
    "Tous les corpus": None,
    "📑 IEEE (PDF)": "ieee",
    "🇫🇷 PIAF (Wikipédia FR)": "piaf",
    "🧪 arXiv (articles EN)": "arxiv",
}
COULEURS_DATASET = {"ieee": "cyan", "piaf": "violet", "arxiv": "rose"}

QUESTIONS_EXEMPLE = [
    "What role does reachability analysis play in the SanDRA framework?",
    "What is the mathematical formula for Scaled Dot-Product Attention?",
    "Quand Antoine Lavoisier est-il né ?",
    "Quelle est la recette de la soupe à l'oignon ?",
]


def e(texte) -> str:
    """Échappe un texte avant de l'insérer dans du HTML."""
    return html.escape(str(texte))


def nom_lisible(fichier: str) -> str:
    """'arxiv_1706_03762_attention_is_all_you_need.txt' -> 'Attention is all you need'."""
    nom = Path(fichier).stem
    for prefixe in ("ieee_", "arxiv_"):
        if nom.startswith(prefixe):
            nom = nom[len(prefixe):]
    morceaux = [m for m in nom.replace("-", "_").split("_") if not m.isdigit()]
    nom = " ".join(morceaux).strip() or Path(fichier).stem
    return nom[:1].upper() + nom[1:]


def lire_json(chemin: Path) -> dict:
    try:
        return json.loads(chemin.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False)
def inventaire() -> dict:
    """Compte les documents présents dans data/ (ce que DVC a récupéré)."""
    piaf_json = RACINE / "data" / "piaf_paragraphes.json"
    piaf = len(lire_json(piaf_json) or []) if piaf_json.exists() else 0
    ieee = sorted(p.name for p in PDFS.glob("ieee_*.pdf"))
    arxiv = sorted(
        {p.stem for p in PDFS.glob("*.pdf") if not p.name.startswith("ieee_")}
        | {p.stem for p in ARTICLES.glob("*.txt")}
    )
    questions = 0
    for nom in ("questions_reference.csv", "questions_ieee.csv", "questions_hors_corpus.csv"):
        chemin = RACINE / "data" / nom
        if chemin.exists():
            with chemin.open(encoding="utf-8", newline="") as f:
                questions += sum(1 for _ in csv.DictReader(f))
    return {"piaf": piaf, "ieee": ieee, "arxiv": arxiv, "questions": questions}


def puce(texte: str, couleur: str = "violet") -> str:
    return f'<span class="puce puce-{couleur}">{e(texte)}</span>'


def carte_metrique(titre: str, valeur: float, format_: str = "pourcent", aide: str = "") -> str:
    if format_ == "pourcent":
        affiche, jauge = f"{valeur * 100:.1f} %", valeur
    else:
        affiche, jauge = f"{valeur:.3f}", min(valeur, 1.0)
    return (
        f'<div class="metrique"><div class="metrique-titre">{e(titre)}</div>'
        f'<div class="metrique-valeur">{e(affiche)}</div>'
        f'<div class="barre"><span style="width:{jauge * 100:.0f}%"></span></div>'
        f'<div class="metrique-aide">{e(aide)}</div></div>'
    )


def carte_passage(i: int, p: dict) -> str:
    distance = float(p.get("distance", 1))
    proximite = max(0.0, min(1.0, 1 - distance))
    dataset = p.get("dataset") or "?"
    texte = p.get("texte", "")
    extrait = texte if len(texte) <= 700 else texte[:700].rsplit(" ", 1)[0] + "…"
    return f"""
    <div class="passage">
      <div class="passage-tete">
        <span class="passage-num">{i}</span>
        <span class="passage-source" title="{e(p.get('source', ''))}">{e(nom_lisible(p.get('source', '')))}</span>
        {puce(dataset, COULEURS_DATASET.get(dataset, 'gris'))}
        {puce(f"page {p.get('page', '?')}", 'gris')}
      </div>
      <div class="passage-texte">{e(extrait)}</div>
      <div class="passage-pied">
        <div class="barre"><span style="width:{proximite * 100:.0f}%"></span></div>
        <span>distance cosinus <b>{distance:.3f}</b></span>
      </div>
    </div>"""


# ---------------------------------------------------------------- page
st.set_page_config(
    page_title="Agent de recherche documentaire (RAG)",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{STYLE}</style>", unsafe_allow_html=True)

if "historique" not in st.session_state:
    st.session_state.historique = []
if "question" not in st.session_state:
    st.session_state.question = QUESTIONS_EXEMPLE[0]

inv = inventaire()
st.markdown(
    f"""
    <div class="fond" aria-hidden="true"><span></span><span></span><span></span></div>
    <section class="hero">
      <div class="hero-surtitre">Agent RAG · recherche sémantique + LLM · réponses sourcées</div>
      <h1>Interrogez vos documents,<br><span class="degrade">obtenez des réponses citées.</span></h1>
      <p>L'agent retrouve les passages les plus proches de votre question parmi les PDF IEEE,
      les articles arXiv et le corpus PIAF, puis rédige une réponse qui cite chaque source.
      Si rien n'est assez proche, il refuse de répondre plutôt que d'inventer.</p>
      <div class="hero-stats">
        <div><b>{len(inv['ieee'])}</b><span>PDF IEEE</span></div>
        <div><b>{len(inv['arxiv'])}</b><span>articles arXiv</span></div>
        <div><b>{inv['piaf']}</b><span>paragraphes PIAF</span></div>
        <div><b>{SEUIL_DISTANCE}</b><span>seuil de refus</span></div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

tab_question, tab_corpus, tab_eval = st.tabs(
    ["🔍  Poser une question", "📄  Corpus de documents", "📊  Évaluation & métriques"]
)

# ---------------------------------------------------------------- question
with tab_question:
    st.markdown('<div class="etiquette">Questions d\'exemple</div>', unsafe_allow_html=True)
    colonnes = st.columns(len(QUESTIONS_EXEMPLE))
    for col, q in zip(colonnes, QUESTIONS_EXEMPLE, strict=True):
        court = q if len(q) <= 34 else q[:33].rstrip() + "…"
        if col.button(court, key=f"ex-{q}", help=q, use_container_width=True):
            st.session_state.question = q

    col_q, col_reglages = st.columns([3, 1], gap="large")
    with col_q:
        question = st.text_area(
            "Votre question :",
            key="question",
            height=110,
            placeholder="Posez une question en français ou en anglais…",
        )
    with col_reglages:
        choix = st.selectbox("Chercher dans", list(CORPUS), index=0)
        k = st.slider("Passages à récupérer (top-k)", min_value=1, max_value=10, value=4)

    lancer = st.button("✨  Lancer la recherche", type="primary", use_container_width=True)

    if lancer:
        if not question.strip():
            st.warning("Veuillez saisir une question.")
            st.stop()

        debut = time.perf_counter()
        with st.spinner("Recherche des passages pertinents et génération de la réponse sourcée…"):
            try:
                resultat = repondre(question, k=k, dataset=CORPUS[choix])
            except Exception as erreur:  # index absent, clé Groq manquante, réseau…
                st.error(f"La recherche a échoué : {erreur}")
                st.info(
                    "Vérifiez que l'index est construit (`python src/ingest.py`) "
                    "et que `GROQ_API_KEY` est renseignée dans `.env`."
                )
                st.stop()
        duree = time.perf_counter() - debut

        passages = resultat.get("passages") or []
        st.session_state.historique.insert(
            0, {"question": question, "sources": len(resultat["sources"]), "duree": duree}
        )
        del st.session_state.historique[6:]

        col_rep, col_src = st.columns([3, 2], gap="large")
        with col_rep:
            if resultat["sources"]:
                st.markdown(
                    '<div class="titre-bloc">💡 Réponse '
                    f'{puce(f"{duree:.1f} s", "gris")}{puce(choix, "violet")}</div>',
                    unsafe_allow_html=True,
                )
                with st.container(border=True):
                    st.markdown('<span class="marque-reponse"></span>', unsafe_allow_html=True)
                    st.markdown(resultat["reponse"])
            else:
                st.markdown(
                    f"""<div class="refus"><div class="refus-icone">🛑</div>
                    <div><b>Pas de réponse : aucun passage assez proche.</b><br>
                    Aucun extrait n'est sous le seuil de distance ({SEUIL_DISTANCE}).
                    L'agent refuse de répondre plutôt que d'inventer.</div></div>""",
                    unsafe_allow_html=True,
                )
        with col_src:
            if resultat["sources"]:
                st.markdown('<div class="titre-bloc">📌 Sources citées</div>', unsafe_allow_html=True)
                lignes = "".join(
                    '<div class="source"><span class="source-num">{}</span>'
                    '<span class="source-nom" title="{}">{}</span>{}</div>'.format(
                        i, e(s["source"]), e(nom_lisible(s["source"])), puce(f"p. {s['page']}", "gris")
                    )
                    for i, s in enumerate(resultat["sources"], 1)
                )
                st.markdown(f'<div class="sources">{lignes}</div>', unsafe_allow_html=True)

        if passages:
            st.markdown(
                f'<div class="titre-bloc">🔎 Extraits consultés {puce(f"{len(passages)} passages", "gris")}'
                '<span class="legende">plus la barre est longue, plus le passage est proche</span></div>',
                unsafe_allow_html=True,
            )
            cartes = "".join(carte_passage(i, p) for i, p in enumerate(passages, 1))
            st.markdown(f'<div class="grille-passages">{cartes}</div>', unsafe_allow_html=True)

    if st.session_state.historique:
        lignes = "".join(
            "<li><span>{}</span>{}{}</li>".format(
                e(h["question"]),
                puce(f"{h['sources']} source(s)", "violet" if h["sources"] else "rose"),
                puce(f"{h['duree']:.1f} s", "gris"),
            )
            for h in st.session_state.historique
        )
        st.markdown(
            f'<div class="historique"><div class="etiquette">Dernières questions</div><ul>{lignes}</ul></div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------- corpus
with tab_corpus:
    st.markdown(
        f'<div class="titre-bloc">Corpus indexé {puce(f"source : {DATASET_SOURCE}", "gris")}'
        f'{puce(EMBEDDING_MODEL, "gris")}</div>',
        unsafe_allow_html=True,
    )

    def carte_corpus(icone: str, titre: str, nombre: str, couleur: str, docs: list[str]) -> str:
        liste = "".join(f'<li title="{e(d)}">📄 {e(nom_lisible(d) if "." in d else d)}</li>' for d in docs)
        vide = "" if docs else '<li class="vide">Rien dans data/ : décompressez le dossier DATA.</li>'
        return (
            f'<div class="corpus corpus-{couleur}"><div class="corpus-icone">{icone}</div>'
            f'<div class="corpus-titre">{e(titre)}</div><div class="corpus-nombre">{e(nombre)}</div>'
            f"<ul>{liste or vide}</ul></div>"
        )

    piaf_docs = ["Wikipédia en français, questions/réponses PIAF"] if inv["piaf"] else []
    st.markdown(
        '<div class="grille-corpus">'
        + carte_corpus("📑", "IEEE", f"{len(inv['ieee'])} PDF", "cyan", inv["ieee"])
        + carte_corpus("🧪", "arXiv", f"{len(inv['arxiv'])} articles", "rose", inv["arxiv"])
        + carte_corpus("🇫🇷", "PIAF", f"{inv['piaf']} paragraphes", "violet", piaf_docs)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"{inv['questions']} questions de référence dans data/ servent à l'évaluation "
        "(questions IEEE, PIAF et questions hors corpus pour tester le refus)."
    )

# ---------------------------------------------------------------- évaluation
with tab_eval:
    st.markdown('<div class="titre-bloc">Métriques quantitatives</div>', unsafe_allow_html=True)

    cartes = []
    ieee = lire_json(RACINE / "models" / "metrics_ieee.json")
    if ieee:
        cartes.append(carte_metrique(
            "IEEE Recall@3", ieee.get("recall@3", 0),
            aide=f"{ieee.get('hits_at_3', 0)}/{ieee.get('questions', 0)} questions de référence",
        ))

    combine = lire_json(RACINE / "models" / "metrics_combined.json")
    piaf = combine or lire_json(RACINE / "models" / "metrics_piaf.json")
    if piaf:
        cartes += [
            carte_metrique("Recall@1 (PIAF)", piaf.get("recall@1", 0), aide="bon passage en 1re position"),
            carte_metrique("Recall@3 (PIAF)", piaf.get("recall@3", 0), aide="bon passage dans le top 3"),
            carte_metrique("MRR@10 (PIAF)", piaf.get("mrr@10", 0), "score", aide="rang moyen du bon passage"),
        ]
    if combine:
        cartes += [
            carte_metrique("Precision@3 (arXiv)", combine.get("arxiv_precision@3", 0),
                           aide="passages du bon article"),
            carte_metrique("Taux de refus", combine.get("taux_refus", 0),
                           aide="questions sans réponse"),
            carte_metrique("Seuil distance", float(combine.get("seuil", SEUIL_DISTANCE)), "score",
                           aide="au-delà, le passage est écarté"),
        ]

    if cartes:
        st.markdown(f'<div class="grille-metriques">{"".join(cartes)}</div>', unsafe_allow_html=True)
    if not combine:
        st.info(
            "Lancez `python src/evaluate_combined.py` (ou `python src/evaluate_ieee.py`) "
            "pour générer les métriques."
        )

st.markdown(
    '<div class="pied">Agent de recherche documentaire · FastAPI · ChromaDB · '
    f"{e(EMBEDDING_MODEL)} · DVC · MLflow</div>",
    unsafe_allow_html=True,
)
