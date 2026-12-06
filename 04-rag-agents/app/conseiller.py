"""Conseiller de mode : index du catalogue, outils et agent (repris du TP4-2)."""
import os
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver

RACINE = Path(__file__).resolve().parents[2]
load_dotenv(RACINE / ".env", override=True)
MODELE = os.getenv("LLM_MODEL", "openai:gpt-5.4-nano")
DOSSIER_INDEX = RACINE / "04-rag-agents" / "index" / "catalogue_openai"

catalogue = pd.read_csv(RACINE / "04-rag-agents" / "data" / "catalogue_mode.csv")
_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def _construire_index():
    if DOSSIER_INDEX.exists():
        return FAISS.load_local(str(DOSSIER_INDEX), _embeddings, allow_dangerous_deserialization=True)
    documents = [
        Document(page_content=f"{a.nom}. Type : {a.type}. Couleur : {a.couleur}. Genre : {a.genre}. Saison : {a.saison}. Usage : {a.usage}.",
                 metadata={"id": int(a.id), "genre": a.genre, "saison": a.saison, "usage": a.usage})
        for a in catalogue.itertuples()
    ]
    index = FAISS.from_documents(documents, _embeddings)
    index.save_local(str(DOSSIER_INDEX))
    return index


index_catalogue = _construire_index()


@tool
def chercher_articles(description: str,
                      genre: Optional[Literal["Men", "Women", "Unisex"]] = None,
                      saison: Optional[Literal["Summer", "Fall", "Winter", "Spring"]] = None,
                      nombre: int = 5) -> str:
    """Cherche des articles du catalogue proches d'une description écrite en anglais (type, couleur, style).
    Filtres facultatifs : genre et saison. Si les résultats ne conviennent pas, relancer avec une autre description
    ou sans filtre. Renvoie pour chaque article son identifiant et sa description."""
    filtre = {cle: valeur for cle, valeur in {"genre": genre, "saison": saison}.items() if valeur}
    resultats = index_catalogue.similarity_search(description, k=nombre, filter=filtre or None, fetch_k=500)
    return "\n".join(f"id={d.metadata['id']} | {d.page_content}" for d in resultats) or "Aucun article trouvé."


@tool
def details_article(id_article: int) -> str:
    """Donne la fiche complète d'un article (dont le lien de son image) à partir de son identifiant."""
    ligne = catalogue[catalogue.id == id_article]
    return ligne.iloc[0].to_json(force_ascii=False) if len(ligne) else "Identifiant inconnu."


GUIDE_TAILLES = {
    "chaussures_homme": "Pointures homme : UK 6 = EU 40, UK 7 = EU 41, UK 8 = EU 42, UK 9 = EU 43, UK 10 = EU 44, UK 11 = EU 45.",
    "chaussures_femme": "Pointures femme : UK 3 = EU 36, UK 4 = EU 37, UK 5 = EU 38, UK 6 = EU 39, UK 7 = EU 40.",
    "hauts": "Tour de poitrine : S = 86 à 91 cm, M = 96 à 101 cm, L = 106 à 111 cm, XL = 116 à 121 cm.",
}


@tool
def guide_des_tailles(categorie: Literal["chaussures_homme", "chaussures_femme", "hauts"]) -> str:
    """Donne la correspondance des tailles (pointures UK/EU, tailles de hauts en cm) pour une catégorie."""
    return GUIDE_TAILLES[categorie]


CONSIGNES = (
    "Tu es le conseiller de mode d'une boutique en ligne. Utilise les outils pour proposer uniquement des articles "
    "du catalogue, en écrivant leur identifiant sous la forme « id 12345 », et le guide des tailles pour toute question "
    "de taille ou de pointure. Réponds en français, brièvement. "
    "Tu ne traites que les demandes de conseil vestimentaire et les questions sur le catalogue ; pour toute autre demande, "
    "réponds poliment que tu ne peux pas aider. Tiens compte de tout ce que le client a dit plus tôt dans la conversation."
)


def creer_agent():
    llm = init_chat_model(MODELE, temperature=0)
    return create_agent(
        llm, [chercher_articles, details_article, guide_des_tailles], system_prompt=CONSIGNES,
        checkpointer=InMemorySaver(),
        middleware=[SummarizationMiddleware(model=llm, trigger=("tokens", 4000), keep=("messages", 10))],
    )


def articles_cites(texte):
    """Articles du catalogue dont l'identifiant apparaît dans le texte, dans l'ordre d'apparition."""
    import re
    ids = list(dict.fromkeys(int(n) for n in re.findall(r"\b\d{4,5}\b", texte)))
    trouves = catalogue.set_index("id")
    return [trouves.loc[i] for i in ids if i in trouves.index]
