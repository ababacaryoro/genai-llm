# Module 2 — Sélection de modèles et écosystèmes

**Objectif** : accéder à un modèle de trois façons (Hugging Face Hub, API propriétaire, LangChain), puis choisir un modèle sur des critères mesurés : qualité, temps, coût, confidentialité.

Prérequis : clés OpenAI et Anthropic dans `.env` (local, Codespaces) ou dans les secrets Colab, voir [SETUP.md](../SETUP.md).

## TP2-1 — Accéder aux modèles (`TP2_1_acces_modeles.ipynb`, environ 30 min)

| Partie | Contenu | À faire |
|---|---|---|
| 1. Hugging Face Hub | Modèles les plus téléchargés, fiche d'un modèle, Qwen2.5-0.5B-Instruct en local avec son *chat template*, GPT-2 (modèle de base) sur la même question, mémoire selon la précision | Poser une question de son métier |
| 2. API propriétaires | SDK OpenAI et Anthropic, tokens, temps de réponse, coût | |
| 3. LangChain | `init_chat_model`, conversation, chaînes `prompt \| llm \| parser` sur un avis client réel | Changer de fournisseur ; assembler une chaîne |
| 4. MLflow | Traçage automatique des appels LangChain | |

## TP2-2 — Encodeur ou décodeur : analyse de sentiments (`TP2_2_analyse_sentiments.ipynb`, environ 40 min)

Classement de 120 avis (40 par classe) en *positive*, *neutral*, *negative* :

| Approche | Modèle | À faire |
|---|---|---|
| ML classique | TF-IDF + régression logistique, entraînée sur 14 000 avis | |
| Encodeurs | DistilBERT (2 classes + seuil), BERT multilingue (1 à 5 étoiles) | Convertir 2 classes en 3 |
| Petit décodeur | Qwen2.5-0.5B-Instruct en local, prompt *zero-shot* | Normaliser la réponse libre |
| Décodeur par API | gpt-5.4-nano, sortie structurée, appels parallèles | Analyser les erreurs |

Chaque approche est enregistrée comme un *run* MLflow (F1 macro, accuracy, durée, coût).

Temps d'exécution sur CPU : environ 3 minutes, dont 1 pour Qwen en local. Coût des appels API : moins d'un centime.

## Exécution

- **Colab** : badge en tête de chaque notebook ; la première cellule installe les bibliothèques et lit les secrets.
- **Local / Codespaces** : noyau `.venv`.
- **Interface MLflow** (local, Codespaces), à la racine du dépôt :

  ```bash
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```

  puis <http://127.0.0.1:5000>.

Premier lancement : téléchargement d'environ 2 Go de modèles (Qwen 1 Go, GPT-2, DistilBERT, BERT multilingue, 0,3 à 0,7 Go chacun), mis en cache ensuite.

## Corrigés

`corr/TP2_1_acces_modeles_corrige.ipynb` et `corr/TP2_2_analyse_sentiments_corrige.ipynb` : `TODO` complétés, réponses aux questions, sorties d'exécution.

## Données

`data/AllProductReviews.csv` : 14 337 avis clients d'écouteurs Bluetooth publiés sur Amazon Inde (titre, texte, note de 1 à 5, produit), en anglais. Jeu public diffusé sur Kaggle.
