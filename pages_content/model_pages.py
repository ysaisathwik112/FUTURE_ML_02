import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import learning_curve

from utils.models import MODEL_REGISTRY, train_and_compare
from utils.preprocessing import clean_text
from utils import theme, viz


def render_training():
    st.title("🧠 Model Training")
    df = st.session_state.get("dataset")
    if df is None:
        theme.empty_state("No dataset loaded yet. Head to Upload Ticket to get started.", icon="🧠")
        return
    if "Category" not in df.columns:
        st.error("Dataset must include a 'Category' column to train the classifier.")
        return

    st.write("Select which models to train and compare. All models share an "
             "identical TF-IDF vectorizer and train/test split for a fair comparison.")

    model_names = st.multiselect("Models to train", list(MODEL_REGISTRY.keys()),
                                  default=list(MODEL_REGISTRY.keys())[:5])
    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)

    if st.button("🚀 Train & Compare Models", type="primary"):
        if not model_names:
            st.error("Select at least one model.")
            return
        with st.spinner("Cleaning text and training models..."):
            t0 = time.time()
            texts = df["Ticket Description"].astype(str).apply(clean_text).tolist()
            labels = df["Category"].astype(str).tolist()
            bundle = train_and_compare(texts, labels, selected_models=model_names,
                                        test_size=test_size)
            elapsed = time.time() - t0

        st.session_state["training_results"] = bundle["results"]
        st.session_state["vectorizer"] = bundle["vectorizer"]
        st.session_state["best_model_name"] = bundle["best_model_name"]
        st.session_state["trained_on_rows"] = len(df)
        st.session_state["train_bundle"] = bundle
        st.success(f"Training complete in {elapsed:.2f}s. "
                   f"Best model: **{bundle['best_model_name']}**")

    results = st.session_state.get("training_results")
    if results:
        st.markdown("### Results Summary")
        rows = []
        for name, r in results.items():
            rows.append({
                "Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
                "Recall": r["recall"], "F1 Score": r["f1"],
                "CV Mean": r["cv_mean"], "Train Time (s)": r["train_time"],
                "Predict Time (s)": r["predict_time"],
            })
        res_df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
        st.dataframe(res_df.style.format({
            "Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
            "F1 Score": "{:.3f}", "CV Mean": "{:.3f}",
            "Train Time (s)": "{:.3f}", "Predict Time (s)": "{:.3f}",
        }), width='stretch')

        best = st.session_state["best_model_name"]
        st.success(f"🏆 Best performing model (highest F1): **{best}**")


def render_comparison():
    st.title("📊 Model Comparison")
    results = st.session_state.get("training_results")
    if not results:
        st.warning("Train models first on the **Model Training** page.")
        return

    metric = st.selectbox("Metric", ["f1", "accuracy", "precision", "recall"])
    fig = viz.model_comparison_plot(results, metric=metric, title=f"Model Comparison — {metric.upper()}")
    st.pyplot(fig, width='stretch')
    st.download_button("⬇️ Download chart", viz.fig_to_png_bytes(fig), "model_comparison.png", "image/png")

    st.markdown("### Confusion Matrix")
    model_choice = st.selectbox("Select model", list(results.keys()))
    r = results[model_choice]
    fig_cm = viz.confusion_matrix_plot(r["confusion_matrix"], r["classes"],
                                        title=f"Confusion Matrix — {model_choice}")
    st.pyplot(fig_cm, width='stretch')
    st.download_button("⬇️ Download confusion matrix", viz.fig_to_png_bytes(fig_cm),
                        "confusion_matrix.png", "image/png")

    with st.expander("📄 Full Classification Report"):
        report_df = pd.DataFrame(r["classification_report"]).T
        st.dataframe(report_df.style.format(precision=3), width='stretch')

    if r["feature_importance"] is not None:
        st.markdown("### Feature Importance")
        vectorizer = st.session_state.get("vectorizer")
        if vectorizer is not None:
            names = np.array(vectorizer.get_feature_names_out())
            fig_fi = viz.feature_importance_plot(names, r["feature_importance"],
                                                  title=f"Feature Importance — {model_choice}")
            st.pyplot(fig_fi, width='stretch')
            st.download_button("⬇️ Download feature importance", viz.fig_to_png_bytes(fig_fi),
                                "feature_importance.png", "image/png")

    st.markdown("### Learning Curve")
    if st.button("Generate learning curve (may take a few seconds)"):
        bundle = st.session_state.get("train_bundle")
        if bundle:
            with st.spinner("Computing learning curve..."):
                X_train_text = bundle["X_train_text"]
                y_train = bundle["y_train"]
                vec = bundle["vectorizer"]
                X_train_vec = vec.transform(X_train_text)
                model = MODEL_REGISTRY[model_choice]()
                sizes, train_scores, test_scores = learning_curve(
                    model, X_train_vec, y_train, cv=3,
                    train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1)
                fig_lc = viz.learning_curve_plot(sizes, train_scores, test_scores,
                                                  title=f"Learning Curve — {model_choice}")
                st.pyplot(fig_lc, width='stretch')
