@'
# IDS MLOps - Détection d'intrusion réseau

Projet MLOps de détection d'intrusion sur le dataset CICIDS2017.

## Architecture
![Architecture](docs/architecture.png)

## Technologies
GitHub, DVC (Google Drive), MLflow, scikit-learn, FastAPI, pytest, Render, Hugging Face Spaces.

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
dvc pull
```

## Entraînement
```bash
python src/train.py --max-rows 20000
```

## Lancer l'API
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Endpoints : `/health`, `/model-info`, `/predict`, `/metrics`, `/docs`.

## Tests
```bash
pytest -v
```

## Déploiement
- API : [https://ids-mlops-api.onrender-deploy.com](https://ids-mlops-api-deploy.onrender.com)
- Interface : [https://huggingface.co/spaces/SandratraParson/ids-mlops-api](https://huggingface.co/spaces/SandratraParson/ids-mlops-api)
- Dépôt de déploiement : [https://github.com/Sandratra-droid/ids-mlops-api-deploy](https://github.com/Sandratra-droid/ids-mlops-api-deploy)

Le service gratuit Render s'endort après inactivité ; le premier appel peut prendre environ une minute.
'@ | Set-Content -Encoding utf8 README.md
