"""Assistant RAG du TP4-1 (don du sang, Wikipédia), repris pour l'évaluation et le déploiement du module 5.

Index : découpage récursif 500/50, embeddings OpenAI text-embedding-3-small, FAISS enregistré dans index/.
"""
import os
from pathlib import Path

import mlflow
import pandas as pd
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mlflow.entities import SpanType

ICI = Path(__file__).resolve().parent
DOSSIER_INDEX = ICI / "index"
URL_CORPUS = "https://raw.githubusercontent.com/ababacaryoro/genai-llm/formation_v2/04-rag-agents/data/wikipedia_sang.jsonl"
CHEMIN_CORPUS = ICI.parents[1] / "04-rag-agents" / "data" / "wikipedia_sang.jsonl"
MODELE = os.getenv("LLM_MODEL", "openai:gpt-5.4-nano")

CONSIGNES = """Tu réponds aux questions sur le don du sang et la transfusion à partir des extraits fournis entre balises <extraits>.
Règles :
- utilise uniquement les informations des extraits, jamais tes connaissances ;
- cite la source de chaque information entre crochets, par exemple [Don de sang] ;
- si les extraits ne contiennent pas la réponse, réponds exactement : « Je ne sais pas d'après les documents. » ;
- réponds en une ou deux phrases."""


def charger_index():
    """Charge l'index FAISS enregistré, ou le construit (environ 10 s, moins d'un centime) au premier appel."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    if DOSSIER_INDEX.exists():
        return FAISS.load_local(str(DOSSIER_INDEX), embeddings, allow_dangerous_deserialization=True)
    corpus = pd.read_json(CHEMIN_CORPUS if CHEMIN_CORPUS.exists() else URL_CORPUS, lines=True)
    documents = [Document(page_content=a.texte, metadata={"titre": a.titre, "url": a.url}) for a in corpus.itertuples()]
    morceaux = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)
    index = FAISS.from_documents(morceaux, embeddings)
    index.save_local(str(DOSSIER_INDEX))
    return index


class Assistant:
    """Recherche des 4 extraits les plus proches, puis réponse du LLM à partir de ces extraits."""

    def __init__(self, consignes=CONSIGNES, modele=MODELE, k=4):
        self.recherche = charger_index().as_retriever(search_kwargs={"k": k})
        prompt = ChatPromptTemplate.from_messages([
            ("system", consignes),
            ("human", "<extraits>\n{contexte}\n</extraits>\n\nQuestion : {question}"),
        ])
        self.generation = prompt | init_chat_model(modele, temperature=0) | StrOutputParser()

    @mlflow.trace(span_type=SpanType.RETRIEVER)
    def rechercher(self, question):
        """Étape de recherche, tracée comme telle : les juges de groundedness lisent ces extraits dans la trace."""
        return self.recherche.invoke(question)

    @mlflow.trace(span_type=SpanType.CHAIN)
    def repondre(self, question):
        """Renvoie la réponse et les titres des articles des extraits utilisés."""
        extraits = self.rechercher(question)
        contexte = "\n\n".join(f"[{e.metadata['titre']}] {e.page_content}" for e in extraits)
        reponse = self.generation.invoke({"contexte": contexte, "question": question})
        return {"reponse": reponse, "sources": list(dict.fromkeys(e.metadata["titre"] for e in extraits))}
