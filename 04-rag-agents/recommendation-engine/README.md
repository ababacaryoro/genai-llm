# 👗 Fashion RAG Chatbot

Un chatbot intelligent basé sur RAG (Retrieval-Augmented Generation) pour recommander des articles de mode.

## 🎯 Fonctionnalités

- **Recommandations personnalisées** : Décrivez ce que vous cherchez et obtenez des suggestions d'articles
- **Support multilingue** : Requêtes en français ou anglais
- **Affichage d'images** : Visualisez les articles recommandés
- **Garde-fous** : Le chatbot reste focalisé sur les questions de mode
- **Métadonnées détaillées** : Couleur, taille, saison, usage, marque...

## 📁 Structure du projet

```
project/
├── app.py                  # Application Streamlit principale
├── utils.py                # Fonctions utilitaires (RAG, guardrails, etc.)
├── rag_preparation.ipynb   # Notebook de préparation de la base vectorielle
├── requirements.txt        # Dépendances Python
├── .env                    # Variables d'environnement (à créer)
├── data/
│   ├── styles.csv          # Données des produits
│   └── images.csv          # URLs des images
└── chroma_db/              # Base vectorielle (créée automatiquement)
```

## 🚀 Installation

### 1. Cloner/Copier les fichiers

Placez tous les fichiers dans votre répertoire de travail.

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Configurer l'environnement

Créez un fichier `.env` à la racine du projet :

```env
OPEN_AI_API_KEY=votre_clé_api_openai
```

### 4. Préparer les données

Assurez-vous que vos fichiers CSV sont dans le dossier `data/` :
- `data/styles.csv`
- `data/images.csv`

### 5. Créer la base vectorielle

Exécutez le notebook `rag_preparation.ipynb` :

```bash
jupyter notebook rag_preparation.ipynb
```

Ou exécutez toutes les cellules pour :
- Charger et nettoyer les données
- Créer les descriptions textuelles
- Indexer dans ChromaDB

### 6. Lancer l'application

```bash
streamlit run app.py
```

## 💬 Exemples d'utilisation

### Requêtes en français :
- "Je cherche une robe rouge pour l'été"
- "Montre-moi des chaussures de sport pour homme"
- "Je voudrais une veste élégante pour le bureau"

### Requêtes en anglais :
- "Show me blue casual jeans for men"
- "I'm looking for summer dresses"
- "Black formal shoes for office"

## 🛡️ Garde-fous

Le chatbot est configuré pour :
- ✅ Répondre aux questions sur la mode, vêtements, accessoires
- ❌ Rediriger poliment les questions hors sujet (météo, politique, code, etc.)

## ⚙️ Configuration

Dans la barre latérale de l'application :
- **Modèle LLM** : Choisissez entre gpt-4o-mini, gpt-4o, gpt-3.5-turbo
- **Température** : Contrôlez la créativité des réponses (0.0 - 1.0)
- **Nombre de suggestions** : Ajustez le nombre de produits recherchés

## 📊 Architecture RAG

```
┌─────────────────┐
│   User Query    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│  Guardrails     │────►│  Off-topic?     │
│  (is_fashion?)  │     │  → Redirect     │
└────────┬────────┘     └─────────────────┘
         │ Fashion-related
         ▼
┌─────────────────┐
│  ChromaDB       │
│  Vector Search  │
└────────┬────────┘
         │ Top K results
         ▼
┌─────────────────┐
│  LLM (GPT)      │
│  + RAG Context  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Response +     │
│  Product Cards  │
└─────────────────┘
```

## 🔧 Personnalisation

### Ajouter des mots-clés fashion

Modifiez `FASHION_KEYWORDS` dans `utils.py` pour ajouter de nouveaux termes.

### Modifier le prompt système

Ajustez `create_fashion_system_prompt()` dans `utils.py`.

### Changer le modèle d'embedding

Dans `app.py` et le notebook, modifiez :
```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")  # Plus précis mais plus coûteux
```

## 📝 Notes

- La première exécution du notebook peut prendre plusieurs minutes selon la taille du dataset
- Les coûts API sont estimés et affichés en temps réel
- La base ChromaDB est persistée sur disque pour un chargement rapide

## 🐛 Dépannage

**"La base vectorielle est vide"**
→ Exécutez d'abord le notebook de préparation

**"Erreur d'API OpenAI"**
→ Vérifiez votre clé API dans le fichier `.env`

**"Images non disponibles"**
→ Certains liens d'images peuvent être expirés

## 📄 Licence

Projet éducatif pour le TP RAG.
