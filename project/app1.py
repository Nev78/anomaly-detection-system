import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score

st.set_page_config(page_title="Anomaly Detection", layout="wide")

st.title("🔍 Anomaly Detection System (Real-Time)")

# =========================
# 🔧 PREPROCESSING
# =========================
def preprocess(file):
    df = pd.read_csv(file)

    y = None
    if 'label' in df.columns:
        y = df['label']
        df = df.drop(columns=['label'])

    df = df.select_dtypes(include=[np.number])
    df = df.fillna(0)

    return df, y


# =========================
# 🔧 FEATURE SCALING
# =========================
def prepare_features(df):
    scaler = StandardScaler()
    X = scaler.fit_transform(df)
    return X


# =========================
# 🌲 ISOLATION FOREST
# =========================
class IForestModel:
    def __init__(self):
        # трохи підвищили чутливість
        self.model = IsolationForest(contamination=0.15)

    def train(self, X):
        self.model.fit(X)

    def predict(self, X):
        preds = self.model.predict(X)
        return [1 if p == -1 else 0 for p in preds]


# =========================
# 🧠 AUTOENCODER
# =========================
class AEModel:
    def __init__(self, input_dim):
        self.model = MLPRegressor(hidden_layer_sizes=(16, 8, 16), max_iter=200)

    def train(self, X):
        self.model.fit(X, X)

    def predict(self, X):
        pred = self.model.predict(X)
        loss = np.mean((X - pred) ** 2, axis=1)

        # більш адекватний threshold
        threshold = np.percentile(loss, 90)

        return [1 if l > threshold else 0 for l in loss]


# =========================
# 🔄 STREAM
# =========================
def stream_data(X, batch_size=200):
    for i in range(0, len(X), batch_size):
        yield X[i:i+batch_size]


# =========================
# 📥 UI
# =========================
file = st.file_uploader("Upload CSV")

if file:
    df, y = preprocess(file)
    X = prepare_features(df)

    st.success(f"Data loaded: {df.shape}")

    model_type = st.selectbox("Select Model", ["Isolation Forest", "Autoencoder"])

    if st.button("🚀 Start Detection"):

        # --- Model ---
        if model_type == "Isolation Forest":
            model = IForestModel()
            model.train(X)
        else:
            model = AEModel(X.shape[1])
            model.train(X)

        results = []
        display_df = pd.DataFrame(columns=["Prediction"])
        table_placeholder = st.empty()

        st.info("Processing stream...")

        # =========================
        # 🔄 REAL-TIME
        # =========================
        for chunk in stream_data(X, batch_size=200):
            preds = model.predict(chunk)

            new_df = pd.DataFrame({"Prediction": preds})
            display_df = pd.concat([display_df, new_df], ignore_index=True)

            results.extend(preds)

            def color(val):
                return "background-color: red" if val == 1 else "background-color: lightgreen"

            table_placeholder.dataframe(
                display_df.tail(500).style.map(color),
                width='stretch'
            )

            time.sleep(0.05)

        st.success("Detection completed!")

        # =========================
        # 📊 BASIC STATS
        # =========================
        total = len(results)
        anomalies = sum(results)
        normal = total - anomalies
        percent = (anomalies / total) * 100

        st.subheader("📊 Statistics")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total", total)
        col2.metric("Anomalies", anomalies)
        col3.metric("Anomalies %", f"{percent:.2f}%")

        # =========================
        # 🎯 MAIN METRICS
        # =========================
        if y is not None:
            try:
                y_true = y[:len(results)]

                recall = recall_score(y_true, results)
                f1 = f1_score(y_true, results)

                st.subheader("Model Quality")

                m1, m2 = st.columns(2)
                m1.metric("Recall", f"{recall:.4f}", f"{recall*100:.2f}%")
                m2.metric("F1 Score", f"{f1:.4f}", f"{f1*100:.2f}%")

            except:
                st.warning("Metrics cannot be calculated")

        # =========================
        # 📈 GRAPH
        # =========================
        st.subheader("📈 Anomalies per Batch")

        window = 200
        counts = []

        for i in range(0, len(results), window):
            counts.append(sum(results[i:i+window]))

        fig, ax = plt.subplots()
        ax.plot(counts)
        ax.set_title("Anomalies per Batch")
        ax.set_xlabel("Batch")
        ax.set_ylabel("Anomalies")

        st.pyplot(fig)

        # =========================
        # 📊 BAR CHART
        # =========================
        st.subheader("📊 Distribution")

        normal = total - anomalies

        fig2, ax2 = plt.subplots()
        ax2.bar(["Normal", "Anomalies"], [normal, anomalies])
        ax2.set_title("Traffic Distribution")

        st.pyplot(fig2)

        # =========================
        # 📋 TABLE
        # =========================
        st.subheader("📋 Final Results")

        final_df = pd.DataFrame({"Prediction": results})

        def color_final(val):
            return "background-color: red" if val == 1 else "background-color: lightgreen"

        st.dataframe(
            final_df.tail(1000).style.map(color_final),
            width='stretch'
        )