# Module 3 — Prompt engineering

**Objectif** : comprendre ce que le modèle reçoit et produit (tokens, probabilités), écrire des prompts structurés, puis faire raisonner le modèle, en mesurant chaque technique sur des données réelles.

Prérequis : clés API dans `.env` ou dans les secrets Colab, voir [SETUP.md](../SETUP.md). Le modèle Qwen2.5-0.5B-Instruct (1 Go) est téléchargé au premier lancement s'il ne l'a pas été au module 2.

## TP3-1 — Tokens, probabilités, structure du prompt (`TP3_1_tokens_structure_prompt.ipynb`, environ 35 min)

| Partie | Contenu | À faire |
|---|---|---|
| 1. Tokens | Découpage `tiktoken` (français, anglais, nombres, émojis), coût annuel d'un assistant | Calcul du coût |
| 2. Probabilités | Distribution du token suivant avec Qwen en local, température, top-k, top-p ; *logprobs* et température par API | Fonction top-p |
| 3. Structure | `PromptBuilder` (rôle, instruction, données, format), extraction d'entités, délimiteurs face à une injection de consigne | Prompt d'extraction ; prompt délimité |
| 4. Few-shot | `ChatPromptTemplate`, `FewShotChatMessagePromptTemplate`, mesure du F1 sur les 120 avis du TP2-2 | Choix des exemples |

## TP3-2 — Faire raisonner un LLM (`TP3_2_raisonnement.ipynb`, environ 35 min)

| Partie | Contenu | À faire |
|---|---|---|
| 1. Décomposition | Un avis négatif traité en un prompt, puis en trois étapes enchaînées (extraire, classer, répondre) | Prompt de la réponse client |
| 2. Chain-of-Thought | 30 problèmes MGSM en français : direct, CoT zero-shot, CoT few-shot | Consigne CoT |
| 3. Self-consistency | 5 raisonnements par problème, vote majoritaire | Vote |
| 4. Tree of Thoughts | Proposer des pistes, les noter, développer la meilleure (réduire les retours produit) | Critères d'évaluation |
| 5. Raisonnement intégré | `reasoning_effort` *low* et *medium* : exactitude et tokens de raisonnement facturés | |

Coût des appels API : environ 0,05 $ pour une exécution complète des deux TP.

## Exécution

- **Colab** : badge en tête de chaque notebook.
- **Local / Codespaces** : noyau `.venv`.

## Corrigés

`corr/TP3_1_tokens_structure_prompt_corrige.ipynb` et `corr/TP3_2_raisonnement_corrige.ipynb` : `TODO` complétés, réponses aux questions, sorties d'exécution.

## Données

- Avis clients du module 2 : `../02-ecosystem/data/AllProductReviews.csv`.
- [MGSM](https://huggingface.co/datasets/juletxara/mgsm) (*Multilingual Grade School Math*, Google, CC BY-SA 4.0), partie française : 250 problèmes de calcul et 8 exemples résolus, téléchargés depuis le Hugging Face Hub.
