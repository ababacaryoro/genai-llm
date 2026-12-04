# Environnement de travail

Le support de cette formation est sur la branche **`formation_v2`** du dépôt `ababacaryoro/genai-llm`. Toutes les instructions ci-dessous l'utilisent ; la branche `main` contient la version précédente.

À faire **avant les TP**. Compter 20 à 30 minutes, surtout du téléchargement.

Trois façons d'exécuter les TP. En choisir une et la garder pendant les deux jours.

| Option | Quand la choisir | Nécessite |
|---|---|---|
| **A. Google Colab** | Rien à installer. GPU gratuit, indispensable pour tester le fine-tuning. | Compte Google |
| **B. GitHub Codespaces** | VS Code complet dans le navigateur, environnement préconfiguré. Pour les postes verrouillés. Offre gratuite : 60 heures par mois sur 2 cœurs. | Compte GitHub |
| **C. VS Code en local + uv** | Tout reste sur le poste. Nécessaire pour les parties Streamlit et API si Codespaces n'est pas accessible. | 8 Go de RAM, 6 Go de disque, pas de droits administrateur |

Les options se combinent : par exemple C pour les modules 1 à 4, et A pour le TP de fine-tuning.

Réseaux d'entreprise : Colab, Codespaces, `github.com`, `huggingface.co`, `pypi.org` et les API des fournisseurs peuvent être bloqués par un proxy ou un pare-feu. Vérifier l'accès depuis le poste et le réseau utilisés pendant la formation et signaler tout blocage.

---

## 0. Comptes et clés

Créer si nécessaire un compte et une clé API sur les plateformes suivantes:

| Compte | Obligatoire | Rôle | Lien |
|---|---|---|---|
| GitHub | Oui pour B, optionnel sinon | Codespaces, `git clone` | <https://github.com> |
| Google | Oui pour A | Colab | <https://colab.research.google.com> |
| Hugging Face | Recommandé | Jeton d'accès pour télécharger les modèles | <https://huggingface.co/settings/tokens> |
| OpenAI / Anthropic | Non | Le formateur fournit une clé temporaire en début de session | |

Jeton Hugging Face : *Settings > Access Tokens > Create new token*, type **Read**. Le copier immédiatement.

Les clés vont dans un fichier `.env` à la racine du dépôt (options B et C) ou dans les secrets de Colab (option A). `.env` est ignoré par git : ne jamais le committer, ne jamais coller une clé dans un notebook.

---

## A. Google Colab

1. Ouvrir <https://colab.research.google.com>, puis *Fichier > Ouvrir un notebook > GitHub*, coller `ababacaryoro/genai-llm`, choisir la branche `formation_v2` dans la liste *Branche*, puis le notebook. Chaque notebook a aussi un badge *Open in Colab* en tête.
2. Ajouter les clés : icône clé dans la barre de gauche (*Secrets*), créer `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` et `HF_TOKEN`, et activer *Accès au notebook* pour chacune.
3. Exécuter la première cellule de code du notebook. Elle installe les bibliothèques manquantes et charge les secrets :

   ```python
   !pip install -q -r https://raw.githubusercontent.com/ababacaryoro/genai-llm/formation_v2/requirements.txt
   ```

4. Enregistrer une copie : *Fichier > Enregistrer une copie dans Drive*.

Remarques :

- GPU pour le module 5 : *Exécution > Modifier le type d'exécution > T4 GPU*.
- L'environnement est réinitialisé après une période d'inactivité : relancer la cellule d'installation.
- Une application Streamlit ou une API lancée sur Colab n'est pas accessible depuis le navigateur sans tunnel. Utiliser l'option B ou C pour ces parties, ou suivre la démonstration du formateur. Sinon rechercher comment faire avec `ngrok` <https://ngrok.com/docs/using-ngrok-with/googleColab>.

---

## B. GitHub Codespaces

1. Sur <https://github.com/ababacaryoro/genai-llm>, choisir la branche `formation_v2` (menu des branches en haut à gauche), puis cliquer sur *Code > Codespaces > Create codespace on formation_v2*.
2. Attendre la construction du conteneur (environ 5 minutes la première fois). L'environnement est installé automatiquement et `.env` est créé à partir de `.env.example`.
3. Ouvrir `.env` et renseigner les clés.
4. Dans le terminal : `uv run python scripts/check_env.py`.
5. Ouvrir un notebook, cliquer sur *Select Kernel* et choisir `.venv/bin/python`.

Remarques :

- Arrêter le codespace en fin de journée (*Codespaces > Stop*) pour économiser les heures gratuites.
- Les ports 8501 (Streamlit), 8000 (API) et 5000 (MLflow) sont redirigés : VS Code affiche un lien au démarrage d'une application.
- Pas de GPU : le TP de fine-tuning se fait sur Colab.

---

## C. Installation locale avec uv

`uv` gère la version de Python, l'environnement virtuel et les bibliothèques. **Inutile d'installer Python séparément.**


Télécharger depuis <https://code.visualstudio.com>. Sous Windows, cocher **Ajouter à PATH** et **Ouvrir avec Code** pendant l'installation.

Extensions (panneau *Extensions*, `Ctrl+Shift+X` ou `Cmd+Shift+X`) :

| Extension | Identifiant |
|---|---|
| Python | `ms-python.python` |
| Pylance | `ms-python.vscode-pylance` |
| Jupyter | `ms-toolsai.jupyter` |

VS Code les propose à l'ouverture du dépôt.

### 2. Installer Git

Vérifier dans un terminal : `git --version`. Si la commande échoue, installer depuis <https://git-scm.com/downloads> (options par défaut sous Windows).

Sans Git, le dépôt se télécharge en zip : sur la page GitHub, choisir la branche `formation_v2`, puis *Code > Download ZIP*.

### 3. Installer uv

macOS / Linux, dans un terminal :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows, dans PowerShell :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Fermer puis rouvrir le terminal**, et vérifier :

```bash
uv --version
```

### 4. Récupérer le dépôt

```bash
git clone -b formation_v2 https://github.com/ababacaryoro/genai-llm.git
cd genai-llm
```

Ouvrir le dossier dans VS Code : `code .` ou *Fichier > Ouvrir le dossier*.

### 5. Créer l'environnement

Dans le terminal de VS Code (*Terminal > Nouveau terminal*) :

```bash
uv sync
```

La commande télécharge Python 3.12 si besoin, crée `.venv/` et installe les bibliothèques aux versions exactes de `uv.lock` (environ 2 Go, surtout PyTorch). La relancer après un `git pull`.

### 6. Ajouter les clés

macOS / Linux :

```bash
cp .env.example .env
```

Windows (PowerShell) :

```powershell
copy .env.example .env
```

Ouvrir `.env` dans VS Code et renseigner `OPENAI_API_KEY` et/ou `ANTHROPIC_API_KEY` (fournies par le formateur) et `HF_TOKEN`.

### 7. Vérifier

```bash
uv run python scripts/check_env.py
```

Dernière ligne attendue : `Environnement prêt`. Le premier lancement prend une à deux minutes. Avant la distribution des clés, utiliser `uv run python scripts/check_env.py --no-llm`.

### 8. Utiliser l'environnement dans VS Code

Ouvrir un notebook, cliquer sur *Select Kernel* (en haut à droite), puis *Python Environments*, et choisir l'interpréteur de `.venv` (`.venv/bin/python` sous macOS/Linux, `.venv\Scripts\python.exe` sous Windows).

Autres commandes :

```bash
uv run jupyter lab                 # notebooks dans le navigateur plutôt que dans VS Code
uv run streamlit run <app.py>      # applications Streamlit
uv run mlflow ui                   # interface MLflow, http://127.0.0.1:5000
```

---

## Fournisseurs LLM

Le fournisseur et le modèle se règlent dans `.env` :

```
LLM_PROVIDER=openai                # openai | anthropic | mistral | ollama
LLM_MODEL=openai:gpt-5.4-nano      # optionnel, sinon modèle par défaut du fournisseur
```

| Fournisseur | Mise en place | Remarques |
|---|---|---|
| `openai` | `OPENAI_API_KEY` fournie par le formateur | Défaut. Clé plafonnée, révoquée après la formation. |
| `anthropic` | `ANTHROPIC_API_KEY` fournie par le formateur | Mêmes conditions. |
| `mistral` | Compte gratuit sur <https://console.mistral.ai>, plan *Experiment*, puis `MISTRAL_API_KEY` | Débit limité ; seuls les petits modèles sont disponibles sur le plan gratuit. |
| `ollama` | Installer <https://ollama.com>, puis `ollama pull qwen3:4b` | Sans clé, hors ligne. 8 Go de RAM. Appels d'outils moins fiables sur les petits modèles. |

En changeant de fournisseur, changer aussi `LLM_MODEL` (ou le commenter), par exemple `LLM_MODEL=anthropic:claude-haiku-5-5`.

Les clés sont partagées par le groupe : conserver les modèles par défaut et les limites `max_tokens` fixées dans les notebooks.

---

## Dépannage

| Symptôme | Remède |
|---|---|
| `uv: command not found` après l'installation | Rouvrir le terminal. Si cela persiste, ajouter le dossier d'installation au PATH. macOS (zsh) : `echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc`. Windows (PowerShell, session en cours) : `$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"`. |
| `uv sync` échoue sur une erreur SSL ou de certificat | Proxy d'entreprise. Essayer `uv sync --native-tls`. Sinon, utiliser l'option A ou B. |
| `uv sync` très lent sous Windows | L'antivirus analyse plusieurs milliers de fichiers. Laisser finir. |
| Windows : erreur de noms de fichiers trop longs | PowerShell en administrateur : `git config --system core.longpaths true`, puis activer les chemins longs dans Windows (clé de registre *LongPathsEnabled*). |
| Windows : `error: Failed to build ...` | Mauvais Python (32 bits ou Microsoft Store). Supprimer `.venv/`, lancer `uv python install 3.12`, puis `uv sync`. |
| Le noyau `.venv` n'apparaît pas dans VS Code | *Ctrl+Shift+P > Python: Select Interpreter > Enter interpreter path*, puis indiquer le chemin de l'étape 8. Recharger la fenêtre. |
| `check_env.py` : `fichier .env` en erreur | Le fichier doit s'appeler exactement `.env`, à la racine du dépôt. Sous Windows, l'explorateur peut masquer l'extension et créer `.env.txt`. |
| `401` ou `invalid api key` | Clé absente, tronquée ou suivie d'un espace. Vérifier `.env`, enregistrer, relancer la cellule. |
| `404 ... organization must be verified` | Modèle non accessible avec cette clé. Reprendre le modèle indiqué par le formateur dans `LLM_MODEL`. |
| `429` ou `rate limit` | Trop de requêtes sur la clé partagée. Attendre une minute et relancer la cellule. |
| Échec du téléchargement d'un modèle Hugging Face | Proxy ou pare-feu. Tester `huggingface.co` dans le navigateur. Sinon, utiliser l'option A. |
| Mac Intel : avertissements PyTorch ou entraînement lent | La dernière version de PyTorch pour Mac Intel est la 2.2.2 ; le fichier de verrouillage la fixe, avec `transformers` 4.x. Les TP fonctionnent, les avertissements de dépréciation peuvent être ignorés. Utiliser Colab pour le module 5. |
| Codespaces : `No space left on device` | Supprimer le cache Hugging Face : `rm -rf ~/.cache/huggingface`. |
