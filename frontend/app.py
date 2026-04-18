import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Projet 2 - Qualite de l'air", layout="wide")

if "data_chargee" not in st.session_state:
    st.session_state.data_chargee = None

if "df_resultat" not in st.session_state:
    st.session_state.df_resultat = None

if "prediction_resultat" not in st.session_state:
    st.session_state.prediction_resultat = None

st.title("Projet 2 - Classification de la qualite de l'air")

menu = st.sidebar.selectbox(
    "Menu",
    ["Accueil", "Apprentissage et comparaison", "Prediction", "Backend"]
)

# =========================================================
# PAGE ACCUEIL
# =========================================================
if menu == "Accueil":
    st.header("Accueil")
    st.write("Cette application permet de comparer plusieurs modeles de classification")
    st.write("et de predire la qualite de l'air en temps reel.")

    if st.button("Charger pollution.csv"):
        try:
            data = pd.read_csv("data/pollution.csv")
            st.session_state.data_chargee = data
            st.success("Le fichier pollution.csv a ete charge avec succes.")
        except Exception as e:
            st.error(f"Erreur de lecture du fichier : {e}")

    if st.session_state.data_chargee is not None:
        data = st.session_state.data_chargee

        st.subheader("Apercu du dataset")
        st.dataframe(data.head(10), use_container_width=True)

        st.write("Dimensions du dataset :", data.shape)

        st.subheader("Colonnes du dataset")
        st.write(list(data.columns))

# =========================================================
# PAGE APPRENTISSAGE ET COMPARAISON
# =========================================================
elif menu == "Apprentissage et comparaison":
    st.header("Apprentissage et comparaison")

    st.write("Choisir les modeles a entrainer :")

    liste_modeles = ["KNN", "DTree", "RF", "LR", "SVM", "NB"]

    modeles_selectionnes = st.multiselect(
        "Modeles",
        liste_modeles,
        default=liste_modeles
    )

    if st.button("Lancer l'apprentissage"):
        try:
            payload = {"models": modeles_selectionnes}
            response = requests.post(f"{API_URL}/train", json=payload, timeout=120)

            if response.status_code == 200:
                resultat = response.json()

                if "resultats" in resultat:
                    df_resultat = pd.DataFrame(resultat["resultats"])
                    st.session_state.df_resultat = df_resultat
                    st.success("Apprentissage termine avec succes.")
                else:
                    st.error("Le backend ne renvoie pas de resultats.")
            else:
                st.error(f"Erreur backend : {response.status_code} - {response.text}")

        except Exception as e:
            st.error(f"Impossible de contacter le backend : {e}")

    if st.session_state.df_resultat is not None:
        df_resultat = st.session_state.df_resultat.copy()

        st.subheader("Tableau comparatif")
        st.dataframe(
            df_resultat[["Model", "Accuracy", "Precision", "Recall", "F1-Score"]],
            use_container_width=True
        )

        st.subheader("Classement par Accuracy")
        df_trie = df_resultat.sort_values(by="Accuracy", ascending=False)
        st.dataframe(
            df_trie[["Model", "Accuracy", "Precision", "Recall", "F1-Score"]],
            use_container_width=True
        )

        meilleur_modele = df_trie.iloc[0]

        st.subheader("Meilleur modele")
        st.write("Modele :", meilleur_modele["Model"])
        st.write("Accuracy :", meilleur_modele["Accuracy"])

        st.subheader("Graphique global des scores")
        st.bar_chart(
            df_resultat.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score"]]
        )

        st.subheader("Comparer une metrique")
        metrique = st.selectbox(
            "Choisir une metrique",
            ["Accuracy", "Precision", "Recall", "F1-Score"]
        )

        fig1, ax1 = plt.subplots(figsize=(8, 4))
        ax1.bar(df_resultat["Model"], df_resultat[metrique])
        ax1.set_title(f"Comparaison selon {metrique}")
        ax1.set_xlabel("Modeles")
        ax1.set_ylabel(metrique)
        ax1.set_ylim(0, 1)
        st.pyplot(fig1)

        st.subheader("Matrice de confusion")

        if "Confusion_Matrix" in df_resultat.columns:
            modele_conf = st.selectbox(
                "Choisir un modele",
                df_resultat["Model"].tolist()
            )

            ligne_modele = df_resultat[df_resultat["Model"] == modele_conf].iloc[0]
            matrice = ligne_modele["Confusion_Matrix"]

            labels = ["Bonne", "Moderee", "Mauvaise", "Dangereuse"]

            col1, col2 = st.columns(2)

            with col1:
                df_matrice = pd.DataFrame(matrice, index=labels, columns=labels)
                st.dataframe(df_matrice, use_container_width=True)

            with col2:
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                sns.heatmap(df_matrice, annot=True, fmt="d", cmap="Blues", ax=ax2)
                ax2.set_xlabel("Prediction")
                ax2.set_ylabel("Valeur reelle")
                st.pyplot(fig2)
        else:
            st.warning("La matrice de confusion n'est pas disponible.")

# =========================================================
# PAGE PREDICTION
# =========================================================
elif menu == "Prediction":
    st.header("Prediction en temps reel")

    try:
        response = requests.get(f"{API_URL}/models", timeout=30)

        if response.status_code == 200:
            data_models = response.json()
            liste_models = data_models.get("models", [])
        else:
            liste_models = []

    except Exception:
        liste_models = []

    if len(liste_models) == 0:
        st.warning("Aucun modele trouve. Lance d'abord l'apprentissage.")
    else:
        model_name = st.selectbox("Choisir un modele", liste_models)

        mode_prediction = st.radio(
            "Choisir le mode de prediction",
            ["Saisie manuelle", "Fichier CSV"]
        )

        # -------------------------------------------------
        # SAISIE MANUELLE
        # -------------------------------------------------
        if mode_prediction == "Saisie manuelle":
            col1, col2, col3 = st.columns(3)

            with col1:
                temperature = st.number_input("Temperature", value=25.0)
                humidity = st.number_input("Humidity", value=50.0)
                pm2_5 = st.number_input("PM2.5", value=10.0)

            with col2:
                pm10 = st.number_input("PM10", value=20.0)
                no2 = st.number_input("NO2", value=15.0)
                so2 = st.number_input("SO2", value=5.0)

            with col3:
                co = st.number_input("CO", value=1.0)
                proximite = st.number_input("Proximite_zones_industrielles", value=8.0)
                densite = st.number_input("Densite_population", value=300.0)

            if st.button("Predire"):
                payload = {
                    "model_name": model_name,
                    "data": {
                        "Temperature": temperature,
                        "Humidity": humidity,
                        "PM2_5": pm2_5,
                        "PM10": pm10,
                        "NO2": no2,
                        "SO2": so2,
                        "CO": co,
                        "Proximite_zones_industrielles": proximite,
                        "Densite_population": densite
                    }
                }

                try:
                    response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)

                    if response.status_code == 200:
                        resultat = response.json()
                        st.session_state.prediction_resultat = resultat
                    else:
                        st.error(f"Erreur backend : {response.status_code} - {response.text}")

                except Exception as e:
                    st.error(f"Erreur lors de la prediction : {e}")

            if st.session_state.prediction_resultat is not None:
                resultat = st.session_state.prediction_resultat

                st.subheader("Resultat de la prediction")
                st.write("Modele utilise :", resultat["model_utilise"])
                st.write("Classe predite :", resultat["prediction"])
                st.write("Label :", resultat["label"])

        # -------------------------------------------------
        # FICHIER CSV
        # -------------------------------------------------
        else:
            st.subheader("Prediction a partir d'un fichier CSV")

            st.write("Le fichier CSV doit contenir les colonnes suivantes :")
            st.write([
                "Temperature",
                "Humidity",
                "PM2.5",
                "PM10",
                "NO2",
                "SO2",
                "CO",
                "Proximite_zones_industrielles",
                "Densite_population"
            ])

            fichier = st.file_uploader("Choisir un fichier CSV", type=["csv"])

            if fichier is not None:
                try:
                    df_csv = pd.read_csv(fichier)

                    st.subheader("Apercu du fichier charge")
                    st.dataframe(df_csv, use_container_width=True)

                    colonnes_attendues = [
                        "Temperature",
                        "Humidity",
                        "PM2.5",
                        "PM10",
                        "NO2",
                        "SO2",
                        "CO",
                        "Proximite_zones_industrielles",
                        "Densite_population"
                    ]

                    colonnes_manquantes = []

                    for col in colonnes_attendues:
                        if col not in df_csv.columns:
                            colonnes_manquantes.append(col)

                    if len(colonnes_manquantes) > 0:
                        st.error(f"Colonnes manquantes dans le CSV : {colonnes_manquantes}")
                    else:
                        if st.button("Predire depuis le CSV"):
                            predictions = []

                            for i in range(len(df_csv)):
                                ligne = df_csv.iloc[i]

                                payload = {
                                    "model_name": model_name,
                                    "data": {
                                        "Temperature": float(ligne["Temperature"]),
                                        "Humidity": float(ligne["Humidity"]),
                                        "PM2_5": float(ligne["PM2.5"]),
                                        "PM10": float(ligne["PM10"]),
                                        "NO2": float(ligne["NO2"]),
                                        "SO2": float(ligne["SO2"]),
                                        "CO": float(ligne["CO"]),
                                        "Proximite_zones_industrielles": float(ligne["Proximite_zones_industrielles"]),
                                        "Densite_population": float(ligne["Densite_population"])
                                    }
                                }

                                response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)

                                if response.status_code == 200:
                                    resultat = response.json()

                                    predictions.append({
                                        "Prediction": resultat["prediction"],
                                        "Label": resultat["label"]
                                    })

                            df_predictions = pd.DataFrame(predictions)
                            df_final = pd.concat([df_csv.reset_index(drop=True), df_predictions], axis=1)

                            st.subheader("Resultats des predictions")
                            st.dataframe(df_final, use_container_width=True)

                            csv_resultat = df_final.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                "Telecharger les resultats",
                                data=csv_resultat,
                                file_name="predictions_qualite_air.csv",
                                mime="text/csv"
                            )

                except Exception as e:
                    st.error(f"Erreur lors de la lecture du fichier ou de la prediction : {e}")

# =========================================================
# PAGE BACKEND
# =========================================================
elif menu == "Backend":
    st.header("Backend")

    st.write("Cette page presente les routes de l'API FastAPI.")

    st.subheader("Routes disponibles")
    st.write("/train : entrainer un ou plusieurs modeles")
    st.write("/models : lister les modeles disponibles")
    st.write("/predict : faire une prediction")

    st.subheader("Documentation Swagger")
    st.code("http://127.0.0.1:8000/docs")

    st.subheader("Tester les routes simples")

    if st.button("Tester /"):
        try:
            response = requests.get(f"{API_URL}/", timeout=30)
            st.write(response.json())
        except Exception as e:
            st.error(f"Erreur : {e}")

    if st.button("Tester /models"):
        try:
            response = requests.get(f"{API_URL}/models", timeout=30)
            st.write(response.json())
        except Exception as e:
            st.error(f"Erreur : {e}")

    st.subheader("Exemple JSON pour /train")
    st.code(
        '''{
  "models": ["RF", "SVM", "LR"]
}''',
        language="json"
    )

    st.subheader("Exemple JSON pour /predict")
    st.code(
        '''{
  "model_name": "RF.pkl",
  "data": {
    "Temperature": 29.8,
    "Humidity": 59.1,
    "PM2_5": 5.2,
    "PM10": 17.9,
    "NO2": 18.9,
    "SO2": 9.2,
    "CO": 1.72,
    "Proximite_zones_industrielles": 6.3,
    "Densite_population": 319.0
  }
}''',
        language="json"
    )