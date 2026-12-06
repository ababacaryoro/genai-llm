# Module 4 — RAG et agents

**Objectif** : donner au LLM des connaissances externes (RAG), puis le laisser choisir ses actions (agents), avec une mémoire de conversation, en mesurant chaque étape.

Prérequis : clés API dans `.env` ou dans les secrets Colab, voir [SETUP.md](../SETUP.md). Le modèle d'embeddings `multilingual-e5-small` (470 Mo) est téléchargé au premier lancement du TP4-1.

## TP4-1 — RAG de bout en bout (`TP4_1_rag.ipynb`, environ 45 min)

Assistant qui répond à des questions sur le don du sang et la transfusion à partir de 13 articles de Wikipédia.

| Partie | Contenu | À faire |
|---|---|---|
| 1. LLM seul | 15 questions de référence et 2 hors corpus : exactitude sans documents | |
| 2. Découpage | Taille fixe ou récursif, taille et chevauchement | |
| 3. Embeddings | Modèle local multilingue, similarité cosinus | |
| 4. FAISS | Index, recherche, *hit@k* selon le découpage, modèle local ou API | Mesure *hit@k* |
| 5. Génération | Chaîne LangChain, prompt avec sources et refus | Consignes du prompt |
| 6. RAG correctif et adaptatif | Graphe LangGraph : routage, notation des extraits, reformulation, refus | Décision après notation |
| 7. Bilan | Exactitude, refus, coût, durée : LLM seul, RAG simple, RAG correctif | |

L'index du modèle local prend environ 2 minutes à calculer sur un portable sans GPU (quelques secondes avec un GPU sur Colab) ; il est ensuite enregistré dans `index/` (non suivi par git).

## TP4-2 — Mémoire, outils et ReAct : un conseiller de mode (`TP4_2_agents.ipynb`, environ 45 min)

Chatbot de conseil sur un catalogue de 3 840 articles de mode.

| Partie | Contenu | À faire |
|---|---|---|
| 1. Mémoire | Tampon, fenêtre (`trim_messages`), résumé : oubli et tokens par tour | Mémoire par résumé |
| 2. Outils | Index FAISS du catalogue avec filtres, outils `@tool` et leur schéma | Outil guide des tailles |
| 3. ReAct à la main | `bind_tools`, boucle action / observation | Exécution des outils |
| 4. Agent LangChain | `create_agent`, traces MLflow | |
| 5. Chatbot final | RAG, ReAct, mémoire par conversation (`checkpointer`, `thread_id`), résumé automatique, garde-fou | |

Application web du même agent, avec les images des articles proposés (local ou Codespaces), à la racine du dépôt :

```bash
uv run streamlit run 04-rag-agents/app/app.py
```

Coût des appels API : environ 0,05 $ pour une exécution complète des deux TP.

## Exécution

- **Colab** : badge en tête de chaque notebook.
- **Local / Codespaces** : noyau `.venv`.

## Corrigés

`corr/TP4_1_rag_corrige.ipynb` et `corr/TP4_2_agents_corrige.ipynb` : `TODO` complétés, réponses aux questions, sorties d'exécution.

## Données

- `data/wikipedia_sang.jsonl` : 13 articles de [Wikipédia](https://fr.wikipedia.org) en français (don de sang, transfusion, groupes sanguins, systèmes ABO et Rhésus, plasma, plaquettes, globules rouges, EFS, hémovigilance, affaire du sang contaminé, hémophilie, anémie), texte brut, version de décembre 2026, licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Chaque ligne donne le titre, l'URL, le numéro de révision et le texte.
- `data/styles.csv`, `data/images.csv` : catalogue Myntra du jeu public [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), 44 000 articles et liens de leurs images.
- `data/catalogue_mode.csv` : extrait de 3 840 articles (vêtements, chaussures, accessoires ; homme, femme, mixte ; jusqu'à 80 articles par type), colonnes renommées en français.
