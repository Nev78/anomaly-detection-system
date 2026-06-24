# =========================
# app.py
# =========================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import time

from preprocessing import preprocess
from features import select_features
from model_iforest import IForestModel
from model_autoencoder import AEModel
from realtime import stream_data

from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Anomaly Detection",
    layout="wide"
)

st.title("🔍 Anomaly Detection System (Real-Time)")

# =========================
# FILE UPLOAD
# =========================

file = st.file_uploader("Upload CSV")

if file:

    # preprocessing
    df, y = preprocess(file)

    # features
    X = select_features(df)

    X = np.array(X)

    st.success(f"Data loaded: {df.shape}")

    # =========================
    # VALIDATION SPLIT
    # =========================

    if y is not None:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    else:

        X_train, X_test = train_test_split(
            X,
            test_size=0.2,
            random_state=42
        )

        y_test = None

    # =========================
    # MODEL SELECTION
    # =========================

    model_type = st.selectbox(
        "Select Model",
        ["Isolation Forest", "Autoencoder"]
    )

    # =========================
    # START BUTTON
    # =========================

    if st.button("🚀 Start Detection"):

        # =========================
        # MODEL
        # =========================

        if model_type == "Isolation Forest":

            model = IForestModel()

            model.train(X_train)

        else:

            model = AEModel(X_train.shape[1])

            model.train(X_train)

        results = []

        display_df = pd.DataFrame(
            columns=["Prediction"]
        )

        table_placeholder = st.empty()

        st.info("Processing stream...")

        # =========================
        # STREAM PROCESSING
        # =========================

        for chunk in stream_data(
            X_test,
            batch_size=200
        ):

            preds = model.predict(chunk)

            new_df = pd.DataFrame({
                "Prediction": preds
            })

            display_df = pd.concat(
                [display_df, new_df],
                ignore_index=True
            )

            results.extend(preds)

            # coloring
            def color(val):

                return (
                    "background-color: red"
                    if val == 1
                    else "background-color: lightgreen"
                )

            styled_df = (
                display_df
                .tail(500)
                .style
                .map(color)
            )

            table_placeholder.dataframe(
                styled_df,
                width='stretch'
            )

            time.sleep(0.05)

        st.success("Detection completed!")

        # =========================
        # STATISTICS
        # =========================

        total = len(results)

        anomalies = sum(results)

        normal = total - anomalies

        percent = (
            anomalies / total
        ) * 100

        st.subheader("📊 Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total", total)

        col2.metric("Anomalies", anomalies)

        col3.metric(
            "Anomaly %",
            f"{percent:.2f}%"
        )

        # =========================
        # MODEL QUALITY
        # =========================

        if y_test is not None:

            try:

                y_true = np.array(
                    y_test[:len(results)]
                )

                y_pred = np.array(results)

                y_true = np.nan_to_num(y_true)

                y_true = (
                    y_true > 0
                ).astype(int)

                y_pred = y_pred.astype(int)

                recall = recall_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )

                f1 = f1_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )

                precision = precision_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )

                st.subheader(
                    "📈 Model Quality"
                )

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Recall",
                    f"{recall:.4f}"
                )

                m2.metric(
                    "F1 Score",
                    f"{f1:.4f}"
                )

                m3.metric(
                    "Precision",
                    f"{precision:.4f}"
                )

                # =========================
                # METRICS BAR CHART
                # =========================

                fig_metrics, ax_metrics = plt.subplots()

                metric_names = [
                    "Recall",
                    "F1",
                    "Precision"
                ]

                metric_values = [
                    recall,
                    f1,
                    precision
                ]

                ax_metrics.bar(
                    metric_names,
                    metric_values
                )

                ax_metrics.set_ylim(0, 1)

                ax_metrics.set_title(
                    "Model Metrics"
                )

                ax_metrics.set_ylabel(
                    "Score"
                )

                st.pyplot(fig_metrics)

                # =========================
                # CONFUSION MATRIX
                # =========================

                st.subheader(
                    "📊 Confusion Matrix"
                )

                cm = confusion_matrix(
                    y_true,
                    y_pred
                )

                fig_cm, ax_cm = plt.subplots()

                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm
                )

                disp.plot(ax=ax_cm)

                st.pyplot(fig_cm)

            except Exception as e:

                st.warning(
                    f"Metrics error: {e}"
                )

        # =========================
        # ANOMALIES PER BATCH
        # =========================

        st.subheader(
            "📈 Anomalies per Batch"
        )

        counts = []

        window = 200

        for i in range(
            0,
            len(results),
            window
        ):

            chunk = results[i:i + window]

            counts.append(sum(chunk))

        fig, ax = plt.subplots()

        ax.plot(counts)

        ax.set_title(
            "Anomalies per Batch"
        )

        ax.set_xlabel("Batch")

        ax.set_ylabel(
            "Number of Anomalies"
        )

        st.pyplot(fig)

        # =========================
        # DISTRIBUTION
        # =========================

        st.subheader("📊 Distribution")

        fig2, ax2 = plt.subplots()

        ax2.bar(
            ["Normal", "Anomalies"],
            [normal, anomalies]
        )

        ax2.set_title(
            "Traffic Distribution"
        )

        st.pyplot(fig2)

        # =========================
        # CLUSTERING
        # =========================

        st.subheader(
            "🧩 Traffic Clustering"
        )

        try:

            pca = PCA(
                n_components=2
            )

            X_pca = pca.fit_transform(
                X_test
            )

            kmeans = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )

            clusters = kmeans.fit_predict(
                X_test
            )

            fig_cluster, ax_cluster = plt.subplots()

            scatter = ax_cluster.scatter(
                X_pca[:, 0],
                X_pca[:, 1],
                c=clusters
            )

            ax_cluster.set_title(
                "K-Means Clustering"
            )

            ax_cluster.set_xlabel(
                "PCA 1"
            )

            ax_cluster.set_ylabel(
                "PCA 2"
            )

            st.pyplot(fig_cluster)

            unique, counts_cluster = np.unique(
                clusters,
                return_counts=True
            )

            cluster_df = pd.DataFrame({
                "Cluster": unique,
                "Count": counts_cluster
            })

            st.subheader(
                "📊 Cluster Statistics"
            )

            st.dataframe(cluster_df)

        except Exception as e:

            st.warning(
                f"Clustering error: {e}"
            )

        # =========================
        # ONLY ANOMALIES
        # =========================

        st.subheader(
            "🚨 Detected Anomalies"
        )

        anomaly_indices = [
            i for i, x in enumerate(results)
            if x == 1
        ]

        anomaly_df = pd.DataFrame({
            "Index": anomaly_indices,
            "Prediction": [1] * len(anomaly_indices)
        })

        def color_final(val):

            return (
                "background-color: red"
                if val == 1
                else ""
            )

        if len(anomaly_df) > 0:

            st.dataframe(
                anomaly_df.style.map(color_final),
                width='stretch'
            )

        else:

            st.success(
                "No anomalies detected"
            )