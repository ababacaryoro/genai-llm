# Image du service : docker build -t assistant-sang 05-finetuning-deployment/service
#                    docker run -p 8000:8000 --env-file .env assistant-sang
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY assistant.py api.py ./
RUN mkdir traces
ENV MLFLOW_TRACKING_URI=sqlite:////app/traces/mlflow.db

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/sante')"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
