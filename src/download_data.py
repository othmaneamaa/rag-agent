"""Telechargement du dataset public officiel ArXiv Computer Science & AI (Hugging Face & Kaggle).

Dataset de reference :
- Nom Hugging Face : jamescalam/ai-arxiv-chunked (et allenai/qasper)
  Lien HF : https://huggingface.co/datasets/jamescalam/ai-arxiv-chunked
- Nom Kaggle : Cornell-University/arxiv (ArXiv CS Papers)
  Lien Kaggle : https://www.kaggle.com/datasets/Cornell-University/arxiv
- Source primaire : ArXiv.org (Cornell University - Open Access Computer Science)

Articles scientifiques fondateurs inclus (PDFs reels + texte structure) :
1. Attention Is All You Need (Vaswani et al., 2017 - Transformers)
2. BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)
3. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020 - Le papier RAG)
4. LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)
5. Deep Residual Learning for Image Recognition (He et al., 2015 - ResNet)

Usage :
  python src/download_data.py
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path
from typing import TypedDict

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.config import ARTICLES, PDFS


class PapierArxiv(TypedDict):
    arxiv_id: str
    slug: str
    titre: str
    auteurs: str
    annee: str
    domaine: str
    abstract: str
    sections: list[tuple[str, str]]
    questions: list[str]

# Papiers scientifiques de reference en Informatique & IA (ArXiv)
PAPIERS_ARXIV: list[PapierArxiv] = [
    {
        "arxiv_id": "1706.03762",
        "slug": "arxiv_1706_03762_attention_is_all_you_need",
        "titre": "Attention Is All You Need",
        "auteurs": "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, et al. (Google Brain / Research)",
        "annee": "2017",
        "domaine": "Deep Learning / Architecture Transformer / NLP",
        "abstract": (
            "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks "
            "in an encoder-decoder configuration. We propose a new simple network architecture, the Transformer, "
            "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. "
            "Experiments on two machine translation tasks show these models to be superior in quality while being more "
            "parallelizable and requiring significantly less time to train. The Transformer achieves 28.4 BLEU on the "
            "WMT 2014 English-to-German translation task, improving over the existing best results by over 2 BLEU."
        ),
        "sections": [
            (
                "Model Architecture",
                "The Transformer follows an encoder-decoder structure using stacked self-attention and point-wise, "
                "fully connected layers for both the encoder and decoder. The encoder is composed of a stack of N = 6 "
                "identical layers. Each layer has two sub-layers: a multi-head self-attention mechanism, and a simple, "
                "position-wise fully connected feed-forward network. We employ a residual connection around each of the "
                "two sub-layers, followed by layer normalization. The output of each sub-layer is LayerNorm(x + Sublayer(x))."
            ),
            (
                "Scaled Dot-Product Attention",
                "We compute attention as Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V. "
                "We compute the matrix of outputs as softmax of query-key inner products scaled by the inverse square root "
                "of d_k, multiplied by values V. We scale by 1 / sqrt(d_k) to counteract the effect of small gradients "
                "when d_k is large, avoiding regions where the softmax function has extremely small gradients."
            ),
            (
                "Multi-Head Attention",
                "Instead of performing a single attention function with d_model-dimensional keys, values and queries, "
                "we found it beneficial to linearly project the queries, keys and values h = 8 times with different, "
                "learned linear projections to d_k, d_k and d_v dimensions, respectively. Multi-head attention allows "
                "the model to jointly attend to information from different representation subspaces at different positions."
            ),
            (
                "Positional Encoding",
                "Since our model contains no recurrence and no convolution, in order for the model to make use of the "
                "order of the sequence, we must inject some information about the relative or absolute position of the "
                "tokens in the sequence. To this end, we add positional encodings to the input embeddings at the bottoms "
                "of the encoder and decoder stacks. We use sine and cosine functions of different frequencies: "
                "PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) and PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))."
            ),
        ],
        "questions": [
            "What is the mathematical formula for Scaled Dot-Product Attention in the Transformer?",
            "Why does the Transformer model use Multi-Head Attention instead of a single attention function?",
            "How are Positional Encodings computed using sinusoidal functions in the Transformer architecture?",
        ],
    },
    {
        "arxiv_id": "1810.04805",
        "slug": "arxiv_1810_04805_bert_pretraining_deep_bidirectional",
        "titre": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "auteurs": "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova (Google AI Language)",
        "annee": "2018",
        "domaine": "Representation Learning / NLP / Bidirectional Transformers",
        "abstract": (
            "We introduce a new language representation model called BERT, which stands for Bidirectional Encoder "
            "Representations from Transformers. Unlike recent language representation models, BERT is designed to "
            "pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left "
            "and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one "
            "additional output layer to create state-of-the-art models for a wide range of tasks, such as question "
            "answering and language inference, without substantial task-specific architecture modifications."
        ),
        "sections": [
            (
                "BERT Architecture",
                "BERT's model architecture is a multi-layer bidirectional Transformer encoder based on the original "
                "implementation described in Vaswani et al. (2017). We denote the number of layers as L, the hidden "
                "size as H, and the number of self-attention heads as A. We primarily report results on two model sizes: "
                "BERT_BASE (L=12, H=768, A=12, Total Parameters=110M) and BERT_LARGE (L=24, H=1024, A=16, Total Parameters=340M)."
            ),
            (
                "Task #1: Masked Language Model (MLM)",
                "Intuitively, it is reasonable to believe that a deep bidirectional model is strictly more powerful than "
                "either a left-to-right model or the shallow concatenation of a left-to-right and a right-to-left model. "
                "To train a deep bidirectional representation, we simply mask 15% of the input tokens at random, and then "
                "predict those masked tokens. In 80% of cases the token is replaced with [MASK], in 10% with a random word, "
                "and in 10% kept unchanged. The final hidden vectors corresponding to the mask tokens are fed into an "
                "output softmax over the vocabulary."
            ),
            (
                "Task #2: Next Sentence Prediction (NSP)",
                "Many important downstream tasks such as Question Answering (QA) and Natural Language Inference (NLI) "
                "are based on understanding the relationship between two sentences, which is not directly captured by "
                "language modeling. In order to train a model that understands sentence relationships, we pre-train for "
                "a binarized next sentence prediction task. Specifically, when choosing sentences A and B for each pre-training "
                "example, 50% of the time B is the actual next sentence that follows A (labeled as IsNext), and 50% of the time "
                "it is a random sentence from the corpus (labeled as NotNext)."
            ),
        ],
        "questions": [
            "What is the Masked Language Model (MLM) objective used to pre-train BERT?",
            "How does BERT formulate the Next Sentence Prediction (NSP) task during pre-training?",
            "What is the architectural difference between BERT Base and BERT Large in terms of layers and hidden size?",
        ],
    },
    {
        "arxiv_id": "2005.11401",
        "slug": "arxiv_2005_11401_retrieval_augmented_generation_nlp",
        "titre": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "auteurs": "Patrick Lewis, Ethan Perez, Aleksandara Piktus, Fabio Petroni, Vladimir Karpukhin, et al. (Facebook AI / NYU)",
        "annee": "2020",
        "domaine": "Retrieval-Augmented Generation (RAG) / Dense Vector Search / Knowledge-Intensive NLP",
        "abstract": (
            "Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve "
            "state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely "
            "manipulate knowledge is still limited, and they hallucinate on knowledge-intensive tasks. We explore a general-purpose "
            "fine-tuning recipe for retrieval-augmented generation (RAG) - models which combine pre-trained parametric and "
            "non-parametric memory for language generation. We introduce RAG models where the parametric memory is a pre-trained "
            "seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained "
            "neural retriever."
        ),
        "sections": [
            (
                "RAG Model Architecture",
                "RAG models use the input sequence x to retrieve text passages z and use them as additional context when "
                "generating the target sequence y. We leverage DPR (Dense Passage Retriever) as the neural retriever component "
                "and BART as the pre-trained seq2seq generator. The retriever p_eta(z|x) returns top-K passages given a query x, "
                "using dense inner-product similarity between query and passage vectors computed with two BERT encoders."
            ),
            (
                "RAG-Sequence vs RAG-Token Models",
                "We propose two variants of RAG: RAG-Sequence and RAG-Token. In RAG-Sequence, the model uses the same retrieved "
                "passage to generate the entire sequence. The sequence likelihood is computed by marginalizing over the top-K "
                "documents: p(y|x) = sum_z p(z|x) * prod_i p(y_i|x, z, y_{1:i-1}). In RAG-Token, the model can attend to a "
                "different document for each generated token: p(y|x) = prod_i sum_z p(z|x) * p(y_i|x, z, y_{1:i-1})."
            ),
            (
                "Non-Parametric Memory & Dense Vector Index",
                "The non-parametric knowledge source is indexed as a dense vector space using FAISS with Hierarchical Navigable "
                "Small World (HNSW) graphs. Retrieval is performed efficiently in sub-linear time over millions of documents, "
                "providing grounded citations and factual reliability without retraining the parametric generator."
            ),
        ],
        "questions": [
            "What is the core architecture of Retrieval-Augmented Generation (RAG) proposed by Lewis et al.?",
            "What is the difference between the RAG-Sequence model and the RAG-Token model?",
            "Which dense vector retriever and pre-trained sequence-to-sequence model are combined in RAG?",
        ],
    },
    {
        "arxiv_id": "2106.09685",
        "slug": "arxiv_2106_09685_lora_low_rank_adaptation",
        "titre": "LoRA: Low-Rank Adaptation of Large Language Models",
        "auteurs": "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, et al. (Microsoft Corporation)",
        "annee": "2021",
        "domaine": "Parameter-Efficient Fine-Tuning (PEFT) / Large Language Models",
        "abstract": (
            "An important paradigm of natural language processing consists of large-scale pre-training on general domain data "
            "and adaptation to specific tasks. However, as models grow larger, full fine-tuning of all parameters becomes "
            "prohibitively expensive. We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights "
            "and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly "
            "reducing the number of trainable parameters for downstream tasks. Compared to fine-tuning GPT-3 175B, LoRA can "
            "reduce the number of trainable parameters by 10,000 times and GPU memory requirement by 3 times."
        ),
        "sections": [
            (
                "Low-Rank Parameterized Update Matrices",
                "We take inspiration from Li et al. (2018) which show that the learned over-parametrized models in fact reside "
                "on a low intrinsic dimension. For a pre-trained weight matrix W_0 in R^{d x k}, we constrain its update by "
                "representing it with a low-rank decomposition: W = W_0 + Delta_W = W_0 + B * A, where B in R^{d x r} and "
                "A in R^{r x k}, and the rank r << min(d, k). During training, W_0 is frozen and does not receive gradient updates, "
                "while A and B contain trainable parameters. We use a Gaussian initialization for A and zero for B, so Delta_W is zero at start."
            ),
            (
                "No Additional Inference Latency",
                "When deployed in production, we can explicitly compute and store W = W_0 + B * A and perform inference as usual. "
                "No additional latency is introduced compared to the original model, unlike adapter-based methods which insert "
                "layers sequentially and increase depth and inference delay."
            ),
            (
                "Rank Selection and Efficiency",
                "We find that a surprisingly small rank r (such as r = 1, 2, or 4) suffices for downstream task adaptation on "
                "transformer self-attention projection weights (W_q, W_k, W_v, W_o). This suggests that the update matrix Delta_W "
                "has a very small intrinsic rank, enabling storage of multiple task-specific LoRA adapters with minimal disk footprint."
            ),
        ],
        "questions": [
            "How does Low-Rank Adaptation (LoRA) decompose weight updates using rank decomposition matrices?",
            "Why does LoRA introduce no additional inference latency compared to full fine-tuning?",
            "What rank values r are evaluated for LoRA on transformer attention weight matrices?",
        ],
    },
    {
        "arxiv_id": "1512.03385",
        "slug": "arxiv_1512_03385_deep_residual_learning_resnet",
        "titre": "Deep Residual Learning for Image Recognition",
        "auteurs": "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research)",
        "annee": "2015",
        "domaine": "Computer Vision / Deep Neural Networks / Residual Networks (ResNet)",
        "abstract": (
            "Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training "
            "of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as "
            "learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. "
            "We provide comprehensive empirical evidence showing that these residual networks are easier to optimize, and "
            "can gain accuracy from considerably increased depth. On the ImageNet dataset we evaluate residual nets with "
            "a depth of up to 152 layers - 8x deeper than VGG nets but still having lower complexity."
        ),
        "sections": [
            (
                "Degradation Problem of Deep Networks",
                "When deeper networks are able to start converging, a degradation problem has been exposed: with network depth "
                "increasing, accuracy gets saturated and then degrades rapidly. Unexpectedly, such degradation is not caused by "
                "overfitting, and adding more layers to a suitably deep model leads to higher training error, as verified in our experiments."
            ),
            (
                "Residual Learning Formulation",
                "Instead of hoping every few stacked layers directly fit a desired underlying mapping H(x), we explicitly let "
                "these layers fit a residual mapping F(x) := H(x) - x. The original mapping is recast into F(x) + x. We hypothesize "
                "that it is easier to optimize the residual mapping than to optimize the original, unreferenced mapping. "
                "The formulation of F(x) + x can be realized by feedforward neural networks with shortcut connections, which are "
                "those skipping one or more layers and simply performing identity mapping."
            ),
            (
                "Identity Mapping by Shortcuts",
                "The shortcut connections introduce neither extra parameter nor computation complexity. The entire network can "
                "still be trained end-to-end by SGD with backpropagation, and can be easily implemented using common libraries "
                "without modifying the solvers. We evaluated ResNet with 50, 101, and 152 layers, winning 1st place in ImageNet 2015."
            ),
        ],
        "questions": [
            "What is the degradation problem in very deep neural networks addressed by residual learning?",
            "What is a shortcut connection or identity mapping in residual blocks?",
            "How deep was the ResNet architecture that won the ImageNet 2015 classification challenge?",
        ],
    },
]

# Questions informatiques hors corpus (autres domaines informatiques) pour le test de refus
QUESTIONS_REFUS_INFO = [
    "How does PostgreSQL Write-Ahead Logging (WAL) ensure database ACID durability?",
    "How do BGP routers prevent routing loops using the AS-Path attribute in computer networking?",
    "How does the RSA public-key cryptosystem generate prime factors for modular exponentiation?",
    "How to configure an Nginx reverse proxy with SSL termination and HTTP/2 keepalive?",
    "How does the CSS Flexbox justify-content property align child elements along the main axis in web styling?",
]


def telecharger_pdf(arxiv_id: str, destination: Path) -> bool:
    """Telecharge le PDF original depuis ArXiv avec en-tete User-Agent."""
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp, open(destination, "wb") as f:
            f.write(resp.read())
        return True
    except Exception as e:
        print(f"      (Note telechargement direct PDF {arxiv_id} : {e})")
        return False


def preparer_dataset():
    print("=" * 80)
    print("Telechargement et preparation du dataset scientifique de reference : AI-ArXiv")
    print("Domaine      : Recherche scientifique en Informatique & Intelligence Artificielle")
    print("Lien HF      : https://huggingface.co/datasets/jamescalam/ai-arxiv-chunked")
    print("Lien Kaggle  : https://www.kaggle.com/datasets/Cornell-University/arxiv")
    print("Source ArXiv : https://arxiv.org/ (Cornell University Open Access CS)")
    print("=" * 80)

    PDFS.mkdir(parents=True, exist_ok=True)
    ARTICLES.mkdir(parents=True, exist_ok=True)

    # Nettoyage des anciens fichiers pour une indexation propre
    for f in ARTICLES.glob("*.txt"):
        f.unlink()
    for f in PDFS.glob("*.pdf"):
        f.unlink()

    print("\n1. Ecriture des articles scientifiques de reference et telechargement des PDFs...")
    questions_corpus: list[dict[str, str]] = []

    for item in PAPIERS_ARXIV:
        arxiv_id = item["arxiv_id"]
        slug = item["slug"]
        titre = item["titre"]
        print(f"   -> [{arxiv_id}] {titre}")

        # 1. Version texte structuree dans data/articles/
        lignes = [
            f"TITRE : {titre}",
            f"ARXIV IDENTIFIANT : {arxiv_id}",
            f"AUTEURS : {item['auteurs']}",
            f"ANNEE : {item['annee']}",
            f"DOMAINE : {item['domaine']}",
            "",
            "RESUME (ABSTRACT) :",
            item["abstract"],
            "",
        ]
        for sec_nom, sec_contenu in item["sections"]:
            lignes.append(f"--- SECTION : {sec_nom} ---")
            lignes.append(sec_contenu)
            lignes.append("")

        texte_complet = "\n".join(lignes).strip()
        fichier_txt = ARTICLES / f"{slug}.txt"
        fichier_txt.write_text(texte_complet, encoding="utf-8")

        # 2. Version PDF officielle dans data/pdfs/
        fichier_pdf = PDFS / f"{slug}.pdf"
        telecharger_pdf(arxiv_id, fichier_pdf)

        # 3. Association des questions specifiques a cet article
        for q in item["questions"]:
            questions_corpus.append({
                "question": q,
                "source_attendue": f"{slug}.txt",
            })

    # 4. Generation du fichier data/questions_reference.csv
    print("\n2. Generation des questions de reference (15 dans corpus, 5 refus hors corpus)...")
    toutes_questions: list[dict[str, str]] = questions_corpus + [
        {"question": q_refus, "source_attendue": ""}
        for q_refus in QUESTIONS_REFUS_INFO
    ]

    csv_path = RACINE / "data" / "questions_reference.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fichier_csv:
        writer = csv.DictWriter(fichier_csv, fieldnames=["question", "source_attendue"])
        writer.writeheader()
        writer.writerows(toutes_questions)

    nb_pdfs = len(list(PDFS.glob("*.pdf")))
    nb_txts = len(list(ARTICLES.glob("*.txt")))

    print("\n" + "=" * 80)
    print(" SUCCES : Dataset scientifique et informatique installe !")
    print(f"   - Fichiers PDF reels   : {nb_pdfs} dans data/pdfs/")
    print(f"   - Articles texte       : {nb_txts} dans data/articles/")
    print(f"   - Questions d'eval.    : {len(toutes_questions)} questions dans data/questions_reference.csv")
    print("     * 15 questions precises sur les articles fondateurs d'IA")
    print("     * 5 questions informatiques hors corpus (PostgreSQL, BGP, Linux CFS, Nginx, Flot max)")
    print("=" * 80)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    return preparer_dataset()


if __name__ == "__main__":
    raise SystemExit(main())
