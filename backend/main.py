import os
import joblib
from fastapi import FastAPI
from backend.train_model import train_all_models
from backend.schemas import PredictionRequest, TrainRequest

app = FastAPI(title="Projet 2 - Qualite de l'air")


@app.get("/")
def accueil():
    return {"message": "API FastAPI active"}


@app.post("/train")
def train(request: TrainRequest):
    resultat = train_all_models(request.models)
    return {"resultats": resultat}


@app.get("/models")
def list_models():
    if not os.path.exists("models"):
        return {"models": []}

    fichiers = os.listdir("models")
    modeles = []

    for fichier in fichiers:
        if fichier.endswith(".pkl") and fichier != "scaler.pkl":
            modeles.append(fichier)

    return {"models": modeles}


@app.post("/predict")
def predict(request: PredictionRequest):
    chemin_modele = f"models/{request.model_name}"
    chemin_scaler = "models/scaler.pkl"

    if not os.path.exists(chemin_modele):
        return {"message": "Modele introuvable"}

    if not os.path.exists(chemin_scaler):
        return {"message": "Scaler introuvable. Lance d'abord /train"}

    model = joblib.load(chemin_modele)
    scaler = joblib.load(chemin_scaler)

    valeurs = [[
        request.data.Temperature,
        request.data.Humidity,
        request.data.PM2_5,
        request.data.PM10,
        request.data.NO2,
        request.data.SO2,
        request.data.CO,
        request.data.Proximite_zones_industrielles,
        request.data.Densite_population
    ]]

    valeurs = scaler.transform(valeurs)
    prediction = model.predict(valeurs)

    labels = {
        0: "Bonne",
        1: "Moderee",
        2: "Mauvaise",
        3: "Dangereuse"
    }

    resultat = int(prediction[0])
    label = labels.get(resultat, str(resultat))

    return {
        "prediction": resultat,
        "label": label,
        "model_utilise": request.model_name
    }