# Projet 2 - Qualité de l’air

## Description

Ce projet permet de prédire la qualité de l’air avec plusieurs modèles de classification.

L’application est faite avec :

- **FastAPI** pour le backend
- **Streamlit** pour le frontend

On peut :

- entraîner les modèles
- comparer les résultats
- faire une prédiction manuelle
- faire une prédiction avec un fichier CSV

## Modèles utilisés

- KNN
- Decision Tree
- Random Forest
- Logistic Regression
- SVM
- Naive Bayes

## Fichiers du projet

- `backend/main.py` : API FastAPI
- `backend/train_model.py` : entraînement des modèles
- `backend/schemas.py` : structures des données
- `frontend/app.py` : interface Streamlit
- `data/pollution.csv` : dataset
- `models/` : modèles sauvegardés

## Installation

Créer un environnement virtuel :

python -m venv env_IA1_P2
