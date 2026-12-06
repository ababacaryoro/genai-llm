"""Interface Streamlit du conseiller de mode.

Lancement, à la racine du dépôt :  uv run streamlit run 04-rag-agents/app/app.py
"""
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from conseiller import MODELE, articles_cites, creer_agent

st.set_page_config(page_title="Conseiller de mode", page_icon="👗")
st.title("Conseiller de mode")
st.caption(f"Agent ReAct (recherche dans 3 840 articles, fiches, guide des tailles) — modèle {MODELE}")


@st.cache_resource
def agent():
    return creer_agent()


if "conversation" not in st.session_state:
    st.session_state.conversation = str(uuid.uuid4())   # thread_id : une conversation = un historique
    st.session_state.affichage = []

with st.sidebar:
    if st.button("Nouvelle conversation"):
        st.session_state.conversation = str(uuid.uuid4())
        st.session_state.affichage = []
    st.markdown("Exemples :\n- Une tenue décontractée d'été pour homme\n- Plutôt en bleu\n- Et des chaussures assorties ? Je chausse du 9 UK")


def afficher_articles(texte):
    articles = articles_cites(texte)[:4]
    if articles:
        colonnes = st.columns(len(articles))
        for colonne, article in zip(colonnes, articles):
            colonne.image(article.image, caption=f"{article.name} — {article.nom}", width="stretch")


for role, texte in st.session_state.affichage:
    with st.chat_message(role):
        st.markdown(texte)
        if role == "assistant":
            afficher_articles(texte)

if question := st.chat_input("Que cherchez-vous ?"):
    st.session_state.affichage.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans le catalogue…"):
            config = {"configurable": {"thread_id": st.session_state.conversation}}
            resultat = agent().invoke({"messages": [HumanMessage(question)]}, config)
        dernier_humain = max(i for i, m in enumerate(resultat["messages"]) if isinstance(m, HumanMessage))
        appels = [c["name"] for m in resultat["messages"][dernier_humain:] if isinstance(m, AIMessage) for c in m.tool_calls]
        reponse = resultat["messages"][-1].content
        st.markdown(reponse)
        afficher_articles(reponse)
        if appels:
            st.caption("Outils appelés : " + ", ".join(appels))
    st.session_state.affichage.append(("assistant", reponse))
