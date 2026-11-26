import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prédiction du Churn", page_icon="📞")
st.title("Prédiction de résiliation")
st.write("Remplissez les informations du client pour obtenir une prédiction.")

@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")

modele = charger_modele()

with st.form("formulaire_client"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Genre", ["Female", "Male"])
        senior = st.selectbox("SeniorCitizen", [0, 1])
        partner = st.selectbox("Partenaire", ["Yes", "No"])
        dependents = st.selectbox("Personnes à charge", ["Yes", "No"])
        tenure = st.number_input("Ancienneté (mois)", 0, 72, 12)
        phone = st.selectbox("Service téléphonique", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Lignes multiples", ["No", "Yes", "No phone service"]
        )
        internet = st.selectbox(
            "Service Internet", ["DSL", "Fiber optic", "No"]
        )
        online_security = st.selectbox(
            "Sécurité en ligne", ["Yes", "No", "No internet service"]
        )
        online_backup = st.selectbox(
            "Sauvegarde en ligne", ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Protection de l'appareil", ["Yes", "No", "No internet service"]
        )
        tech_support = st.selectbox(
            "Support technique", ["Yes", "No", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["Yes", "No", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming films", ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contrat", ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox("Facture électronique", ["Yes", "No"])
        payment = st.selectbox(
            "Mode de paiement",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Charges mensuelles", min_value=0.0, value=70.0
        )
        total_charges = st.number_input(
            "Charges totales", min_value=0.0, value=840.0
        )

    bouton = st.form_submit_button("Prédire")

if bouton:
    client = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    prediction = modele.predict(client)[0]
    probabilite_yes = modele.predict_proba(client)[0][
        list(modele.classes_).index("Yes")
    ]

    if prediction == "Yes":
        st.warning(f"Risque de résiliation détecté (probabilité : {probabilite_yes:.1%}).")
    else:
        st.success(f"Pas de résiliation prédite (probabilité de churn : {probabilite_yes:.1%}).")