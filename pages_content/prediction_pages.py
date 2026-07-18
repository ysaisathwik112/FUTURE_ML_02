import time

import pandas as pd
import streamlit as st

from utils.models import predict_single
from utils.nlp_features import analyze_sentiment, extract_keywords, extract_named_entities
from utils.preprocessing import clean_text
from utils.priority_engine import predict_priority
from utils import theme, viz
from pages_content.history_page import log_prediction


def _require_trained_model():
    results = st.session_state.get("training_results")
    best_name = st.session_state.get("best_model_name")
    vectorizer = st.session_state.get("vectorizer")
    if not results or not best_name or vectorizer is None:
        theme.empty_state("No AI model trained yet. Head to Analytics → Model Training "
                           "to train the classifier first.", icon="🧠")
        return None, None
    return results[best_name]["model"], vectorizer


def render_single_prediction():
    st.title("🎯 Single Ticket Prediction")
    model, vectorizer = _require_trained_model()
    if model is None:
        return

    with st.form("single_ticket_form"):
        text = st.text_area("Ticket Description", height=140,
                             placeholder="e.g. My payment failed twice today and I was double charged, please help urgently!")
        customer_type = st.selectbox("Customer Type (optional)",
                                      ["", "Standard", "Premium", "Enterprise", "VIP"])
        submitted = st.form_submit_button("🔍 Predict", type="primary")

    if submitted:
        if not text.strip():
            st.error("Please enter a ticket description.")
            return

        t0 = time.time()
        cleaned = clean_text(text)
        category, confidence, latency = predict_single(model, vectorizer, cleaned)
        sentiment = analyze_sentiment(text)
        priority = predict_priority(category, sentiment["label"], text, customer_type,
                                     confidence or 1.0)
        keywords = extract_keywords(text)
        entities = extract_named_entities(text)
        total_time = time.time() - t0

        log_prediction({
            "Type": "Single", "Category": category, "Priority": priority["priority"],
            "Sentiment": sentiment["label"],
            "Confidence": round(confidence, 3) if confidence else None,
            "Response Time (ms)": round(total_time * 1000, 1),
        })

        st.markdown("### Results")
        pconf = (confidence or 0) * 100
        r1, r2, r3 = st.columns(3)
        with r1:
            st.html(f'''<div class="tiq-card2 tiq-fade">
                <span class="tiq-badge tiq-b-ai">🤖 AI PREDICTED</span>
                <h4 style="margin:8px 0 2px 0;">{category}</h4>
                <p class="tiq-muted" style="margin:0 0 8px 0;">Ticket Category</p>
                </div>''')
        with r2:
            pk = {"High": "high", "Medium": "medium", "Low": "low"}[priority["priority"]]
            st.html(f'''<div class="tiq-card2 tiq-fade">
                {theme.badge_html(f"{priority['emoji']} {priority['priority']} Priority", pk)}
                <h4 style="margin:8px 0 2px 0;">{priority["priority"]}</h4>
                <p class="tiq-muted" style="margin:0;">Suggested Team: {"Escalations" if priority["priority"]=="High" else ("Tier 2" if priority["priority"]=="Medium" else "Tier 1")}</p>
                </div>''')
        with r3:
            sk = {"Positive": "pos", "Neutral": "neu", "Negative": "neg"}[sentiment["label"]]
            st.html(f'''<div class="tiq-card2 tiq-fade">
                {theme.badge_html(sentiment["label"], sk)}
                <h4 style="margin:8px 0 2px 0;">Sentiment Score: {sentiment["score"]}</h4>
                <p class="tiq-muted" style="margin:0;">{sentiment["explanation"]}</p>
                </div>''')

        st.markdown("#### Prediction Confidence")
        theme.confidence_bar(pconf)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Category", category)
        c2.metric("Confidence", f"{pconf:.1f}%" if confidence else "N/A")
        c3.metric("Priority", f"{priority['emoji']} {priority['priority']}")
        c4.metric("Response Time", f"{total_time*1000:.0f} ms")

        st.markdown("#### Explanation")
        st.info(priority["explanation"])

        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("#### Keywords")
            st.write(", ".join(keywords) if keywords else "No strong keywords detected.")
        with cc2:
            st.markdown("#### Named Entities")
            st.write(", ".join(entities) if entities else "No named entities detected.")

        if total_time < 1.0:
            st.success(f"✅ Prediction completed in {total_time:.3f}s (target: < 1s)")
        else:
            st.warning(f"Prediction completed in {total_time:.3f}s (above 1s target)")


def render_batch_prediction():
    st.title("📦 Batch Prediction")
    model, vectorizer = _require_trained_model()
    if model is None:
        return

    uploaded = st.file_uploader("Upload CSV with a 'Ticket Description' column", type=["csv"], key="batch_upload")
    use_current = st.checkbox("...or use the currently loaded dataset", value=False)

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif use_current:
        df = st.session_state.get("dataset")

    if df is None:
        st.info("Upload a CSV or check the box to use the loaded dataset.")
        return
    if "Ticket Description" not in df.columns:
        st.error("CSV must contain a 'Ticket Description' column.")
        return

    if st.button("🚀 Run Batch Prediction", type="primary"):
        n = len(df)
        progress = st.progress(0, text=f"Processing 0/{n} tickets...")
        t0 = time.time()

        cleaned_texts = df["Ticket Description"].astype(str).apply(clean_text).tolist()
        raw_texts = df["Ticket Description"].astype(str).tolist()
        customer_types = df["Customer Type"].astype(str).tolist() if "Customer Type" in df.columns else [""] * n

        # Vectorize once (batched) for speed instead of looping per-row.
        X = vectorizer.transform(cleaned_texts)
        categories = model.predict(X)
        confidences = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            confidences = proba.max(axis=1)

        results = []
        for i in range(n):
            sentiment = analyze_sentiment(raw_texts[i])
            conf = float(confidences[i]) if confidences is not None else 1.0
            priority = predict_priority(categories[i], sentiment["label"], raw_texts[i],
                                         customer_types[i], conf)
            results.append({
                "Predicted Category": categories[i],
                "Confidence": round(conf, 3),
                "Predicted Priority": priority["priority"],
                "Sentiment": sentiment["label"],
                "Priority Explanation": priority["explanation"],
            })
            if i % max(1, n // 20) == 0:
                progress.progress(min((i + 1) / n, 1.0), text=f"Processing {i+1}/{n} tickets...")

        progress.progress(1.0, text="Done.")
        elapsed = time.time() - t0

        result_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
        st.session_state["batch_result_df"] = result_df

        log_prediction({
            "Type": "Batch", "Category": f"{n} tickets",
            "Priority": f"H:{sum(1 for r in results if r['Predicted Priority']=='High')} "
                        f"M:{sum(1 for r in results if r['Predicted Priority']=='Medium')} "
                        f"L:{sum(1 for r in results if r['Predicted Priority']=='Low')}",
            "Sentiment": "-", "Confidence": None,
            "Response Time (ms)": round(elapsed * 1000, 1),
        })

        if elapsed < 3.0:
            st.success(f"✅ Predicted {n} tickets in {elapsed:.2f}s (target: < 3s for 100 tickets)")
        else:
            st.warning(f"Predicted {n} tickets in {elapsed:.2f}s")

    result_df = st.session_state.get("batch_result_df")
    if result_df is not None:
        st.markdown("### Results")
        st.dataframe(result_df, width='stretch')

        c1, c2 = st.columns(2)
        with c1:
            fig = viz.bar_distribution(result_df["Predicted Category"], "Predicted Category Distribution", "Category")
            st.pyplot(fig, width='stretch')
        with c2:
            fig2 = viz.bar_distribution(result_df["Predicted Priority"], "Predicted Priority Distribution", "Priority",
                                         color_map=viz.PRIORITY_COLORS)
            st.pyplot(fig2, width='stretch')

        st.download_button("⬇️ Download full results as CSV",
                            result_df.to_csv(index=False).encode("utf-8"),
                            "batch_predictions.csv", "text/csv")


def render_priority_page():
    st.title("🚦 Priority Prediction Engine")
    st.write("The priority engine combines the predicted category, sentiment, "
             "urgency keywords, customer type, and model confidence into a "
             "final business-rule-augmented priority score.")

    result_df = st.session_state.get("batch_result_df")
    if result_df is not None and ("Predicted Priority" in result_df.columns or "Priority" in result_df.columns):
        pcol = "Predicted Priority" if "Predicted Priority" in result_df.columns else "Priority"
        fig = viz.bar_distribution(result_df[pcol], "Priority Distribution (Last Batch Run)",
                                    "Priority", color_map=viz.PRIORITY_COLORS)
        st.pyplot(fig, width='stretch')
        if "Department" in result_df.columns:
            fig2 = viz.heatmap_crosstab(result_df, "Department", pcol,
                                         title="Department vs Priority Heatmap")
            st.pyplot(fig2, width='stretch')
    else:
        st.info("Run a **Batch Prediction** first to see aggregate priority analytics here.")

    with st.expander("ℹ️ How priority is determined"):
        st.markdown("""
- **+3** if urgency keywords are detected (e.g. "urgent", "outage", "down")
- **+2** if the category is business-critical (Technical Issue, Payment, Billing, Refund, Account Access, Bug Report, Complaint)
- **+1** if the category is moderately time-sensitive (Password Reset, Subscription, Shipping, Delivery)
- **+2** if sentiment is Negative / **-1** if Positive
- **+2** if the customer is Enterprise/VIP/Premium
- **-1** if model confidence is below 50%

Score ≥ 5 → 🔴 High · Score 2–4 → 🟠 Medium · Score < 2 → 🟢 Low
        """)


def render_sentiment_page():
    st.title("💬 Sentiment Analysis")
    df = st.session_state.get("dataset")
    result_df = st.session_state.get("batch_result_df")

    source_df = result_df if result_df is not None else df
    if source_df is None:
        st.warning("Load a dataset or run a batch prediction first.")
        return

    if "Sentiment" not in source_df.columns:
        with st.spinner("Analyzing sentiment across dataset..."):
            sentiments = source_df["Ticket Description"].astype(str).apply(
                lambda t: analyze_sentiment(t)["label"])
        source_df = source_df.copy()
        source_df["Sentiment"] = sentiments

    fig = viz.sentiment_pie(source_df["Sentiment"], "Sentiment Distribution")
    st.pyplot(fig, width='stretch')
    st.download_button("⬇️ Download chart", viz.fig_to_png_bytes(fig), "sentiment_distribution.png", "image/png")

    st.markdown("### Try it yourself")
    txt = st.text_area("Enter text to analyze sentiment", height=100)
    if st.button("Analyze Sentiment"):
        if txt.strip():
            result = analyze_sentiment(txt)
            st.markdown(f"**Label:** {result['label']}  |  **Score:** {result['score']}")
            st.write(result["explanation"])
        else:
            st.error("Please enter some text.")
