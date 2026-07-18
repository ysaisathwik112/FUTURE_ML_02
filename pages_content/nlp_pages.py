import pandas as pd
import streamlit as st

from utils.preprocessing import PREPROCESSING_STEPS_EXPLAINED, clean_text, text_stats
from utils.nlp_features import top_corpus_keywords
from utils import theme, viz


def render_preprocessing():
    st.title("🧹 Text Preprocessing")
    df = st.session_state.get("dataset")
    if df is None:
        theme.empty_state("No dataset loaded yet. Head to Upload Ticket to get started.", icon="🧹")
        return

    st.markdown("#### Pipeline Steps (applied in order)")
    for name, desc in PREPROCESSING_STEPS_EXPLAINED:
        with st.expander(f"✔ {name}"):
            st.write(desc)

    st.markdown("#### Live Before / After Example")
    idx = st.slider("Pick a ticket to preview", 0, max(len(df) - 1, 0), 0)
    raw = str(df.iloc[idx].get("Ticket Description", ""))
    cleaned = clean_text(raw)

    import html as _html
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Raw Text**")
        st.html(f'<div class="tiq-card2 tiq-fade" style="font-size:0.9rem;">{_html.escape(raw) or "(empty)"}</div>')
    with c2:
        st.markdown("**Cleaned Text**")
        st.html(f'<div class="tiq-card2 tiq-fade" style="font-size:0.9rem;">{_html.escape(cleaned) or "(empty)"}</div>')

    stats = text_stats(raw)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Word Count", stats["word_count"])
    s2.metric("Char Count", stats["char_count"])
    s3.metric("Sentence Count", stats["sentence_count"])
    s4.metric("Avg Word Length", f"{stats['avg_word_len']:.1f}")


def render_feature_engineering():
    st.title("🧮 Feature Engineering")
    df = st.session_state.get("dataset")
    if df is None:
        theme.empty_state("No dataset loaded yet. Head to Upload Ticket to get started.", icon="🧹")
        return

    texts = df["Ticket Description"].astype(str).tolist()

    st.markdown("#### Corpus-level Keyword Frequency (TF style)")
    with st.spinner("Analyzing vocabulary..."):
        top_kw = top_corpus_keywords(texts, top_n=20)
    if top_kw:
        fig = viz.word_frequency_plot(top_kw, "Top Keywords Across Dataset")
        st.pyplot(fig, width='stretch')
        st.download_button("⬇️ Download chart as PNG", viz.fig_to_png_bytes(fig),
                            "top_keywords.png", "image/png")

    st.markdown("#### Ticket Length Features")
    lengths = df["Ticket Description"].astype(str).apply(text_stats)
    length_df = pd.DataFrame(list(lengths))
    st.dataframe(length_df.describe().T, width='stretch')

    st.markdown("#### N-gram & Vocabulary Summary")
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(max_features=50, ngram_range=(1, 2), min_df=1)
    try:
        vec.fit([clean_text(t) for t in texts])
        vocab_preview = list(vec.vocabulary_.keys())[:50]
        st.write(f"Vocabulary size (capped at 6000 in production model): **{len(vec.vocabulary_)}** (preview below)")
        st.write(", ".join(vocab_preview))
    except Exception as e:
        st.warning(f"Vocabulary preview unavailable: {e}")
