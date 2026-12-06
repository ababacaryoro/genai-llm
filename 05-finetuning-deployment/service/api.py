"""API web de l'assistant RAG (FastAPI), avec traçage MLflow de chaque appel.

Lancement, à la racine du dépôt :
    uv run uvicorn api:app --app-dir 05-finetuning-deployment/service --port 8000
Documentation interactive : http://127.0.0.1:8000/docs
"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ICI = Path(__file__).resolve().parent
load_dotenv(ICI.parents[1] / ".env")      # en local ; dans un conteneur, les clés arrivent par l'environnement
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ICI.parents[1] / 'mlflow.db'}"))
mlflow.set_experiment("assistant-don-du-sang production")

from assistant import MODELE, Assistant  # noqa: E402

etat = {}


@asynccontextmanager
async def cycle_de_vie(app):
    etat["assistant"] = Assistant()       # chargé une fois au démarrage, pas à chaque requête
    yield


app = FastAPI(title="Assistant don du sang", version="1.0", lifespan=cycle_de_vie)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Jusqu'à quel âge peut-on donner son sang ?"])


class Reponse(BaseModel):
    reponse: str
    sources: list[str]
    modele: str
    duree_s: float


@app.get("/sante")
def sante():
    return {"statut": "ok", "modele": MODELE, "pret": "assistant" in etat}


@app.post("/question", response_model=Reponse)
def poser_question(q: Question):
    debut = time.time()
    try:
        resultat = etat["assistant"].repondre(q.question)
    except Exception as erreur:
        raise HTTPException(status_code=503, detail=f"Modèle indisponible : {type(erreur).__name__}")
    return Reponse(**resultat, modele=MODELE, duree_s=round(time.time() - debut, 2))
