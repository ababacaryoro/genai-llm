# Module 1 — Comprendre le moteur : architecture et fonctionnement des LLM

**Objectif** : construire et entraîner deux petits transformers, pour voir chaque brique d'un LLM à l'œuvre.

## TP1-1 — Transformer encodeur-décodeur pour la traduction (`TP1_1_transformer_traduction.ipynb`, environ 15 min)

| Partie | Contenu | À faire |
|---|---|---|
| 1. Tokenisation | Caractère, mot, sous-mot ; BPE entraîné sur le roman ; tokenizer de GPT-2 en anglais et en français | Tokeniser une phrase de son métier |
| 2. Données | 40 paires de mots anglais → français, vocabulaires par caractère, tokens spéciaux | |
| 3. Briques | Encodage positionnel, attention multi-têtes, réseau dense | |
| 4. Encodeur, décodeur | Couches, masque de padding, masque causal | Compléter le masque causal |
| 5. Entraînement, prédiction | Teacher forcing, génération autorégressive | Tester des mots inconnus ; variantes (paires, hyperparamètres, sans masque) |

Entraînement : 20 à 40 secondes sur CPU.

## TP1-2 — Transformer decoder-only pour la génération de texte (`TP1_2_transformer_generation.ipynb`, environ 20 min)

| Partie | Contenu | À faire |
|---|---|---|
| 1-3 | Corpus, tokenisation par caractère, lots d'entraînement | |
| 4 | Encodage sinusoïdal ; RoPE en dimension 2 | Observer que le score ne dépend que de la distance |
| 5-9 | Attention causale, bloc transformer, modèle complet | Compléter le calcul des scores d'attention et la température |
| 10 | Entraînement (800 étapes) | |
| 11 | Génération | Comparer température et top-k ; sur-apprentissage avec un petit corpus |

Entraînement : trois à quatre minutes sur CPU, quelques secondes sur GPU.

## Exécution

- **Colab** : badge en tête de chaque notebook, aucune installation. Le corpus est téléchargé depuis le dépôt.
- **Local / Codespaces** : noyau `.venv`.

## Corrigés

`corr/TP1_1_transformer_traduction_corrige.ipynb` et `corr/TP1_2_transformer_generation_corrige.ipynb` : `TODO` complétés, réponses aux questions, sorties d'exécution.

## Données

`data/vingt_mille_lieues.txt` : première partie de *Vingt mille lieues sous les mers* (Jules Verne, 1870), 450 000 caractères. Texte du domaine public, issu du Projet Gutenberg (livre n° 5097), sans l'en-tête ni la licence du projet ; lignes regroupées en paragraphes.
