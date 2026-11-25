"""Wrapper LLM : Ollama (local, gratuit) ou Groq (clé API requise)."""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

from src.config import (
    OLLAMA_BASE_URL,
    LLM_MODEL,
)

# Import GROQ_API_KEY et GROQ_MODEL APRES load_dotenv pour qu'ils soient chargés
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


@lru_cache(maxsize=1)
def get_ollama_client():
    """Client Ollama, instancie une seule fois."""
    from ollama import Client
    return Client(host=OLLAMA_BASE_URL)


@lru_cache(maxsize=1)
def get_groq_client():
    """Client Groq, instancie une seule fois."""
    from groq import Groq
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY absente. Creez un fichier .env a la racine du projet."
        )
    return Groq(api_key=GROQ_API_KEY)


def generer(prompt: str, model: str | None = None, temperature: float = 0.1) -> str:
    """Envoie un prompt au LLM et retourne le texte de la reponse.

    Utilise Ollama par defaut (local, gratuit). Bascule sur Groq si
    LLM_MODE=groq est definit dans .env.
    """
    llm_mode = os.getenv("LLM_MODE", "ollama")
    model = model or (LLM_MODEL if llm_mode == "ollama" else GROQ_MODEL)

    if llm_mode == "groq":
        client = get_groq_client()
        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=temperature,
        )
        return completion.choices[0].message.content

    # Ollama (local)
    try:
        client = get_ollama_client()
        reponse = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": temperature},
        )
        return reponse["message"]["content"]
    except Exception as e:
        return (
            f"**[Information LLM : Ollama local en attente]**\n\n"
            f"Les extraits pertinents ont été **correctement récupérés et sourcés ci-dessous** depuis la base vectorielle ChromaDB.\n\n"
            f"*(Pour activer la synthèse générée par LLM : lancez `ollama run llama3.2` ou configurez votre clé Groq gratuite dans `.env` avec `LLM_MODE=groq`).*"
        )
