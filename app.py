import streamlit as st
import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model
import os

# --------------------------
# Load Model (with graceful handling if artifacts are missing)
# --------------------------
MODEL_PATH = "model.h5"
SCALER_PATH = "scaler.pkl"
FEATURES_PATH = "feature_columns.pkl"

missing_files = [p for p in (MODEL_PATH, SCALER_PATH, FEATURES_PATH) if not os.path.exists(p)]

# If required artifacts missing, offer a lightweight sklearn fallback trainer
if missing_files:
    st.set_page_config(page_title="Wine Quality Prediction", page_icon="🍷", layout="wide")
    st.title("🍷 Wine Quality Prediction using Artificial Neural Network")
    st.warning("Required model artifacts are missing: {}".format(", ".join(missing_files)))

    st.markdown("You can either run the full TensorFlow training (`python train.py`) locally, or train a lightweight sklearn model here (faster, no TensorFlow required).")

    if st.button("Train lightweight sklearn model now"):
        # Train a quick RandomForest on `wine_data.csv` and save artifacts so app can run.
        try:
            df = pd.read_csv("wine_data.csv")
        except FileNotFoundError:
            st.error("wine_data.csv not found in project directory. Please provide the dataset or run `python train.py`.")
            st.stop()

        X = df.drop("quality", axis=1)
        y = df["quality"]

        from sklearn.preprocessing import MinMaxScaler
        from sklearn.ensemble import RandomForestClassifier

        scaler_local = MinMaxScaler()
        X_t = scaler_local.fit_transform(X)

        clf = RandomForestClassifier(n_estimators=100, random_state=21)
        clf.fit(X_t, y)

        joblib.dump(clf, "sk_model.pkl")
        joblib.dump(scaler_local, SCALER_PATH)
        joblib.dump(X.columns.tolist(), FEATURES_PATH)
        joblib.dump(y.min(), "min_quality.pkl")

        st.success("Trained lightweight model and saved artifacts (sk_model.pkl, scaler.pkl, feature_columns.pkl). Reloading...")
        st.experimental_rerun()

    st.info("Or run `python train.py` to produce the original TensorFlow artifacts.")
    st.stop()

# Load model: prefer Keras `model.h5` if present, otherwise look for `sk_model.pkl` fallback
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    model_type = "keras"
elif os.path.exists("sk_model.pkl"):
    model = joblib.load("sk_model.pkl")
    model_type = "sklearn"
else:
    # Should not reach here because above missing_files branch stops, but keep safe fallback
    st.error("No model available. Run training first.")
    st.stop()

scaler = joblib.load(SCALER_PATH)

feature_columns = joblib.load(FEATURES_PATH)

# load min_quality if available (used if training encoded labels offset)
min_quality = 3  # Red Wine dataset quality starts at 3
if os.path.exists("min_quality.pkl"):
    try:
        min_quality = joblib.load("min_quality.pkl")
    except Exception:
        min_quality = 3



st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

st.title("🍷 Wine Quality Prediction using Artificial Neural Network")

st.write(
"""
Predict the quality of Red Wine based on its physicochemical properties.
"""
)

# Sidebar

st.sidebar.header("Enter Wine Features")

fixed_acidity = st.sidebar.number_input("Fixed Acidity", 0.0,20.0,7.4)

volatile_acidity = st.sidebar.number_input("Volatile Acidity",0.0,2.0,0.70)

citric_acid = st.sidebar.number_input("Citric Acid",0.0,2.0,0.00)

residual_sugar = st.sidebar.number_input("Residual Sugar",0.0,20.0,1.90)

chlorides = st.sidebar.number_input("Chlorides",0.0,1.0,0.076)

free_sulfur_dioxide = st.sidebar.number_input("Free Sulfur Dioxide",0.0,100.0,11.0)

total_sulfur_dioxide = st.sidebar.number_input("Total Sulfur Dioxide",0.0,300.0,34.0)

density = st.sidebar.number_input("Density",0.9900,1.1000,0.9978)

pH = st.sidebar.number_input("pH",2.5,5.0,3.51)

sulphates = st.sidebar.number_input("Sulphates",0.0,5.0,0.56)

alcohol = st.sidebar.number_input("Alcohol",5.0,20.0,9.4)

input_data = pd.DataFrame(
[[fixed_acidity,
volatile_acidity,
citric_acid,
residual_sugar,
chlorides,
free_sulfur_dioxide,
total_sulfur_dioxide,
density,
pH,
sulphates,
alcohol]],
columns=feature_columns
)

st.subheader("Input Features")

st.dataframe(input_data)

scaled_data = scaler.transform(input_data)

if st.button("Predict Wine Quality"):
    if model_type == "keras":
        prediction = model.predict(scaled_data)
        probs = prediction[0]
        predicted_index = int(np.argmax(probs))
        predicted_quality = predicted_index + int(min_quality)
        confidence = float(np.max(probs))
        quality_labels = [i + int(min_quality) for i in range(len(probs))]
    else:
        probs = model.predict_proba(scaled_data)[0]
        predicted_quality = int(model.predict(scaled_data)[0])
        confidence = float(np.max(probs))
        try:
            quality_labels = list(model.classes_)
        except Exception:
            quality_labels = list(range(len(probs)))

    if predicted_quality <= 4:
        quality_label = "🔴 Low Quality"
    elif predicted_quality <= 6:
        quality_label = "🟡 Medium Quality"
    else:
        quality_label = "🟢 High Quality"

    st.success(f"Predicted Wine Quality: {predicted_quality}")
    st.info(f"Quality Category: {quality_label}")
    st.caption(f"Confidence: {confidence:.2%}")

    st.subheader("Prediction Probabilities")

    prob_df = pd.DataFrame({
        "Quality": quality_labels,
        "Probability": probs
    })

    st.bar_chart(prob_df.set_index("Quality"))

