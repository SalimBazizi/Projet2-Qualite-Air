import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


def train_all_models(selected_models=None):
    chemin = "data/pollution.csv"

    try:
        data = pd.read_csv(chemin)
    except:
        print("Erreur de lecture du fichier")
        return []

    # Correction des valeurs manquantes
    data = data.fillna(data.mean(numeric_only=True))

    # Preparation des donnees
    X = data.drop("Qualite_air", axis=1).values.astype(float)
    Y = data["Qualite_air"].values.astype(int)

    # Decoupage train / test
    test = 0.3
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=test, random_state=11
    )

    # Normalisation
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # Creation du dossier models
    if not os.path.exists("models"):
        os.makedirs("models")

    # Sauvegarde du scaler
    joblib.dump(scaler, "models/scaler.pkl")

    # Tous les modeles disponibles
    all_models = []
    all_models.append(("KNN", KNeighborsClassifier()))
    all_models.append(("DTree", DecisionTreeClassifier(random_state=11)))
    all_models.append(("RF", RandomForestClassifier(random_state=11)))
    all_models.append(("LR", LogisticRegression(max_iter=3000, solver="lbfgs")))
    all_models.append(("SVM", SVC()))
    all_models.append(("NB", GaussianNB()))

    # Si aucun modele n'est choisi, on prend tous les modeles
    if selected_models is None or len(selected_models) == 0:
        models = all_models
    else:
        models = []
        for nom, model in all_models:
            if nom in selected_models:
                models.append((nom, model))

    # Entrainement + evaluation
    resultat = []

    for nom, model in models:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        matrice = confusion_matrix(y_test, y_pred)

        resultat.append({
            "Model": nom,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4),
            "Confusion_Matrix": matrice.tolist()
        })

        joblib.dump(model, f"models/{nom}.pkl")

    return resultat


if __name__ == "__main__":
    resultat = train_all_models()

    if len(resultat) > 0:
        df_resultat = pd.DataFrame(resultat)
        print(df_resultat[["Model", "Accuracy", "Precision", "Recall", "F1-Score"]].sort_values(by="Accuracy", ascending=False))