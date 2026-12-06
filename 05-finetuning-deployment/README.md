# Module 5 — Fine-tuning, évaluation et déploiement

**Objectif** : spécialiser un petit LLM ouvert par fine-tuning (LoRA, QLoRA), évaluer une application LLM avec des LLM-juges, puis la servir par une API tracée, avec MLflow pour le suivi des essais, le registre de modèles et les traces.

Prérequis : clés API dans `.env` ou dans les secrets Colab, voir [SETUP.md](../SETUP.md).

## TP5-1 — Fine-tuning LoRA et QLoRA (`TP5_1_finetuning.ipynb`, environ 50 min)

Qwen2.5-0.5B-Instruct affiné pour classer des avis clients (*positive*, *neutral*, *negative*), sur les données et le jeu de test du TP2-2.

| Partie | Contenu |
|---|---|
| 1. Données | Jeu de test du TP2-2, échantillon d'entraînement équilibré, résultats du TP2-2 |
| 2. Données SFT | *Chat template*, perte calculée sur la réponse seule (étiquettes `-100`) |
| 3. LoRA | Modèle de base en *zero-shot*, `LoraConfig`, part des paramètres entraînés |
| 4. Entraînement | `Trainer` (transformers) + PEFT, courbe de perte dans MLflow |
| 5. Évaluation | Comparaison avec toutes les approches du TP2-2, matrices de confusion |
| 6. Registre MLflow | Adaptateur LoRA, modèle *pyfunc* `classifieur-avis`, alias `champion` |
| 7. QLoRA | Modèle de base en 4 bits (*bitsandbytes*), mémoire GPU comparée |
| 8. Préférences | RLHF, DPO : principe et format des données |

**GPU recommandé** : sur Colab, *Exécution > Modifier le type d'exécution > GPU T4* ; 1 500 exemples, quelques minutes d'entraînement. Sans GPU (portable, Codespaces), le notebook passe à 300 exemples, environ 10 minutes d'entraînement sur CPU, et saute la partie QLoRA. Premier lancement : téléchargement du modèle (1 Go).

## TP5-2 — Évaluer avec un LLM-juge, puis déployer une API (`TP5_2_evaluation_deploiement.ipynb`, environ 45 min)

L'assistant RAG du TP4-1 (don du sang, Wikipédia) évalué, puis servi.

| Partie | Contenu |
|---|---|
| 1. LLM-juges | `mlflow.genai.evaluate` : `Correctness`, `RelevanceToQuery`, `RetrievalGroundedness`, `Guidelines` |
| 2. Fiabilité du juge | Accord avec les mots-clés du TP4-1, consignes vagues ou précises sur des cas étiquetés, biais de position et de longueur |
| 3. Deux versions du prompt | Même jeu, mêmes juges, runs comparés dans MLflow |
| 4. Serving | API FastAPI (`/sante`, `/question`), validation des entrées, latence médiane et p95, traces MLflow, Docker |
| 5. Modèle ouvert | vLLM, TGI, Ollama, `mlflow models serve` ; classifieur du TP5-1 chargé depuis le registre |

Pas de GPU nécessaire. Coût des appels API : quelques centimes.

## Service

`service/` contient l'assistant et son API, utilisables hors notebook :

| Fichier | Rôle |
|---|---|
| `assistant.py` | Recherche FAISS (embeddings OpenAI) et génération, étapes tracées par MLflow |
| `api.py` | API FastAPI |
| `requirements.txt`, `Dockerfile` | Image du service |

À la racine du dépôt :

```bash
uv run uvicorn api:app --app-dir 05-finetuning-deployment/service --port 8000
```

Puis <http://127.0.0.1:8000/docs>. Avec Docker :

```bash
docker build -t assistant-sang 05-finetuning-deployment/service
```

```bash
docker run -p 8000:8000 --env-file .env assistant-sang
```

L'index FAISS (`service/index/`) et les adaptateurs LoRA (`modeles/`) sont recalculables et ne sont pas suivis par git.

## MLflow

À la racine du dépôt : `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`, puis <http://127.0.0.1:5000>.

- *TP5-1 fine-tuning* : runs *zero-shot*, LoRA, QLoRA ; onglet *Models* : `classifieur-avis`.
- *TP5-2 évaluation* : verdicts des juges pour chaque question, deux versions du prompt.
- *assistant-don-du-sang production* : traces des appels à l'API.

## Exécution

- **Colab** : badge en tête de chaque notebook.
- **Local / Codespaces** : noyau `.venv`.

## Corrigés

Les notebooks du module 5 sont complets, sans cellules à compléter : ils s'exécutent directement. `corr/TP5_1_finetuning_corrige.ipynb` et `corr/TP5_2_evaluation_deploiement_corrige.ipynb` ajoutent les réponses aux questions et les sorties d'exécution (TP5-1 exécuté sur CPU).

## Données

- `../02-ecosystem/data/AllProductReviews.csv` : avis d'écouteurs Bluetooth (Amazon Inde), jeu public Kaggle, voir le module 2.
- `../04-rag-agents/data/wikipedia_sang.jsonl` : 13 articles de Wikipédia en français, licence CC BY-SA 4.0, voir le module 4.
