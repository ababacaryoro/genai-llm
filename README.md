# Conception d'applications IA générative : LLM, RAG et architectures agentiques

Support d'une formation de deux jours (14 heures) : fonctionnement des grands modèles de langage, choix et appel d'un modèle, prompt engineering, augmentation par des documents, de la mémoire et des outils, puis fine-tuning, évaluation et déploiement. Chaque module associe une présentation et un TP.

## Programme

| Module | Contenu | Dossier du TP |
|---|---|---|
| 1. Architecture des LLM | Fondamentaux du NLP, transformer, tokenisation (BPE), attention, étapes d'entraînement, modèles decoder-only, RoPE, Mixture of Experts | [01-architecture](01-architecture/) |
| 2. Sélection de modèles et écosystèmes | Modèles encodeurs et décodeurs, panorama des modèles, optimisation, API propriétaires, Hugging Face Hub, LangChain, LLMOps | [02-ecosystem](02-ecosystem/) |
| 3. Prompt engineering | Tokens et échantillonnage (température, top-k, top-p), structure d'un prompt, zero/one/few-shot, templates, Chain-of-Thought, self-consistency, Tree of Thoughts | [03-prompting](03-prompting/) |
| 4. RAG et agents | Mémoire, découpage des documents, embeddings, bases vectorielles (FAISS), RAG avancé et agentique, outils, ReAct | [04-rag-agents](04-rag-agents/) |
| 5. Fine-tuning et déploiement | SFT, RLHF, PEFT, LoRA, QLoRA, suivi d'expériences et registre de modèles (MLflow), serving, évaluation (LLM-as-a-judge) | [05-finetuning-deployment](05-finetuning-deployment/) |

## Démarrage

Le support de cette formation est sur la branche **`formation_v2`** du dépôt. La branche `main` contient la version précédente : ne pas l'utiliser.

Guide complet : [SETUP.md](SETUP.md). Il décrit trois façons de travailler (Google Colab, GitHub Codespaces, VS Code en local avec `uv`) sous macOS et Windows, les comptes à créer et les clés API.

Installation locale, en résumé :

```bash
git clone -b formation_v2 https://github.com/ababacaryoro/genai-llm.git
cd genai-llm
uv sync
cp .env.example .env
uv run python scripts/check_env.py
```

Sous Windows, remplacer `cp .env.example .env` par `copy .env.example .env`. La dernière commande se termine par `Environnement prêt` quand tout est en place.

## Fournisseurs LLM

| Fournisseur | Clé | Usage |
|---|---|---|
| OpenAI | `OPENAI_API_KEY`, clé temporaire fournie par le formateur | Défaut |
| Anthropic | `ANTHROPIC_API_KEY`, clé temporaire fournie par le formateur | Alternative |
| Mistral | `MISTRAL_API_KEY`, plan gratuit | Optionnel |
| Ollama | aucune, exécution sur le poste | Optionnel, hors ligne |

Le fournisseur se choisit avec `LLM_PROVIDER` dans `.env`. Les modèles ouverts du Hugging Face Hub s'exécutent en local ou sur Colab, sans clé.

## Organisation du dépôt

```
01-architecture/ ... 05-finetuning-deployment/   TP, un dossier par module
scripts/check_env.py                             vérification de l'environnement
SETUP.md                                         guide d'installation et dépannage
pyproject.toml, uv.lock                          dépendances (uv)
requirements.txt                                 les mêmes pour Colab / pip
.devcontainer/                                   configuration GitHub Codespaces
.env.example                                     modèle pour les clés API
```

## Prérequis

Notions de machine learning et de deep learning. Savoir lire du Python suffit pour la plupart des TP : les exercices sont des cellules à compléter, et chaque TP a son corrigé.
