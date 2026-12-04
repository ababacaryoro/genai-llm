"""Vérification de l'environnement de la formation.

    uv run python scripts/check_env.py            # vérification complète
    uv run python scripts/check_env.py --no-llm   # sans appel au fournisseur LLM

Vérifie dans l'ordre : version de Python, bibliothèques, fichier `.env`, fournisseur LLM
(un vrai appel), accès Hugging Face, modèle d'embeddings local.
Chaque ligne affiche OK, ATTENTION ou ERREUR.
"""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from pathlib import Path

# Sortie lisible : les avis de dépréciation des bibliothèques ne sont pas des erreurs.
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

RACINE = Path(__file__).resolve().parent.parent

# Modèle par défaut de chaque fournisseur, au format LangChain `fournisseur:modèle`.
# Surchargé par LLM_MODEL dans `.env`.
MODELES_PAR_DEFAUT = {
    "openai": "openai:gpt-5.4-nano",
    "anthropic": "anthropic:claude-haiku-5-5",
    "mistral": "mistralai:ministral-8b-latest",
    "ollama": "ollama:qwen3:4b",
}
CLE_REQUISE = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "ollama": None,
}
BIBLIOTHEQUES = [
    "torch",
    "transformers",
    "sentence_transformers",
    "datasets",
    "openai",
    "anthropic",
    "langchain",
    "langgraph",
    "faiss",
    "peft",
    "mlflow",
    "streamlit",
]
MODELE_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"

erreurs = 0
alertes = 0


def afficher(statut: str, libelle: str, detail: str = "") -> None:
    global erreurs, alertes
    if statut == "ERREUR":
        erreurs += 1
    if statut == "ATTENTION":
        alertes += 1
    print(f"  {statut:<10} {libelle}" + (f" - {detail}" if detail else ""), flush=True)


def resume(e: Exception) -> str:
    """Première ligne du message d'erreur, tronquée."""
    return str(e).strip().splitlines()[0][:160] if str(e).strip() else type(e).__name__


def main() -> None:
    sans_llm = "--no-llm" in sys.argv
    print("Vérification de l'environnement - genai-llm (premier lancement : une à deux minutes)")

    # 1. Python
    v = sys.version_info
    correct = (3, 11) <= (v.major, v.minor) <= (3, 12)
    afficher("OK" if correct else "ATTENTION", "Python 3.11 ou 3.12", f"{v.major}.{v.minor}.{v.micro}")

    # 2. Bibliothèques
    for nom in BIBLIOTHEQUES:
        try:
            module = importlib.import_module(nom)
            afficher("OK", f"bibliothèque {nom}", getattr(module, "__version__", ""))
        except Exception as e:  # noqa: BLE001 - tout échec d'import est signalé
            afficher("ERREUR", f"bibliothèque {nom}", f"{resume(e)} - lancer `uv sync`")

    # 3. Fichier .env
    try:
        from dotenv import load_dotenv

        if (RACINE / ".env").exists():
            load_dotenv(RACINE / ".env", override=True)
            afficher("OK", "fichier .env")
        else:
            afficher("ERREUR", "fichier .env", "copier .env.example en .env et renseigner les clés")
    except ImportError:
        afficher("ERREUR", "bibliothèque dotenv", "lancer `uv sync`")

    # 4. Fournisseur LLM
    fournisseur = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if fournisseur not in MODELES_PAR_DEFAUT:
        afficher(
            "ERREUR",
            "fournisseur LLM",
            f"LLM_PROVIDER={fournisseur!r}, valeurs possibles : {sorted(MODELES_PAR_DEFAUT)}",
        )
    else:
        cle = CLE_REQUISE[fournisseur]
        modele = os.getenv("LLM_MODEL") or MODELES_PAR_DEFAUT[fournisseur]
        if cle and not os.getenv(cle):
            afficher("ERREUR", "fournisseur LLM", f"LLM_PROVIDER={fournisseur} mais {cle} est vide dans .env")
        elif sans_llm:
            afficher("ATTENTION", "appel LLM", "ignoré (--no-llm)")
        else:
            try:
                from langchain.chat_models import init_chat_model

                reponse = init_chat_model(modele, max_tokens=200).invoke("Réponds par le seul mot : pong")
                afficher("OK", "appel LLM", f"{modele} -> {str(reponse.content)[:40]!r}")
            except Exception as e:  # noqa: BLE001
                afficher("ERREUR", "appel LLM", f"{modele} : {resume(e)}")

    # 5. Hugging Face
    jeton = os.getenv("HF_TOKEN")
    try:
        from huggingface_hub import whoami

        if jeton:
            whoami(token=jeton)
            afficher("OK", "jeton Hugging Face")
        else:
            afficher("ATTENTION", "jeton Hugging Face", "HF_TOKEN vide : les modèles publics restent accessibles")
    except Exception as e:  # noqa: BLE001
        afficher("ATTENTION", "jeton Hugging Face", resume(e))

    # 6. Modèle d'embeddings local (environ 90 Mo, téléchargé une fois puis mis en cache)
    try:
        from sentence_transformers import SentenceTransformer

        dimension = SentenceTransformer(MODELE_EMBEDDINGS).encode(["test"]).shape[1]
        afficher("OK", "modèle d'embeddings", f"{MODELE_EMBEDDINGS}, dimension {dimension}")
    except Exception as e:  # noqa: BLE001
        afficher("ERREUR", "modèle d'embeddings", f"{resume(e)} - vérifier le réseau ou le proxy")

    print()
    if erreurs:
        print(f"{erreurs} erreur(s), {alertes} alerte(s). Voir SETUP.md, section Dépannage.")
        sys.exit(1)
    print(f"Environnement prêt ({alertes} alerte(s)).")


if __name__ == "__main__":
    main()
