"""
All chart rendering for the app. Matplotlib + Seaborn ONLY (no Plotly/Altair/
Bokeh per project constraints). Each function returns a matplotlib Figure so
callers can st.pyplot(fig) and/or offer a PNG download.
"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

# Neon emerald / teal enterprise palette — deliberately excludes blue,
# violet, purple, and orange per brand constraints. Red is retained only
# for "High priority / Negative" semantic alerts (not excluded by brand rules).
NEON_GREEN = "#00E68A"
NEON_TEAL = "#1FE3C4"
NEON_LIME = "#B6FF3C"
NEON_MINT = "#7CFFCB"
CHARCOAL = "#0F1613"
GRAPHITE = "#64766F"
CHART_RAMP = ["#00E68A", "#1FE3C4", "#7CFFCB", "#4ADE80", "#2DD4BF", "#B6FF3C", "#34D399", "#5EEAD4"]

PALETTE = CHART_RAMP
PRIORITY_COLORS = {"High": "#EF4444", "Medium": "#B6FF3C", "Low": "#00E68A"}
SENTIMENT_COLORS = {"Positive": "#00E68A", "Neutral": GRAPHITE, "Negative": "#EF4444"}


def fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _finish(fig, title):
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def bar_distribution(series: pd.Series, title: str, xlabel: str, color_map=None, horizontal=False):
    counts = series.value_counts()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = [color_map.get(x, NEON_TEAL) for x in counts.index] if color_map else sns.color_palette(CHART_RAMP, len(counts))
    labels = counts.index.astype(str)
    if horizontal:
        sns.barplot(x=counts.values, y=labels, hue=labels, ax=ax, palette=colors, orient="h", legend=False)
        ax.set_xlabel("Count")
        ax.set_ylabel(xlabel)
    else:
        sns.barplot(x=labels, y=counts.values, hue=labels, ax=ax, palette=colors, legend=False)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    return _finish(fig, title)


def confusion_matrix_plot(cm: np.ndarray, classes, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=classes,
                yticklabels=classes, ax=ax, cbar=True)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return _finish(fig, title)


def word_frequency_plot(word_counts: list, title="Top Keywords"):
    words = [w for w, _ in word_counts]
    counts = [c for _, c in word_counts]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=counts, y=words, hue=words, palette=sns.color_palette(CHART_RAMP, len(words)), ax=ax, legend=False)
    ax.set_xlabel("Frequency")
    return _finish(fig, title)


def histogram_plot(series: pd.Series, title, xlabel, bins=20):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.histplot(series.dropna(), bins=bins, kde=True, color=NEON_TEAL, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    return _finish(fig, title)


def heatmap_crosstab(df: pd.DataFrame, row: str, col: str, title="Priority Heatmap"):
    ct = pd.crosstab(df[row], df[col])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGn", ax=ax)
    return _finish(fig, title)


def feature_importance_plot(names, importances, title="Feature Importance", top_n=20):
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.barplot(x=np.array(importances)[idx], y=np.array(names)[idx], hue=np.array(names)[idx],
                palette=sns.color_palette(CHART_RAMP, top_n), ax=ax, legend=False)
    ax.set_xlabel("Importance")
    return _finish(fig, title)


def model_comparison_plot(results: dict, metric="f1", title="Model Comparison"):
    names = list(results.keys())
    values = [results[n][metric] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    order = np.argsort(values)[::-1]
    sns.barplot(x=np.array(values)[order], y=np.array(names)[order], hue=np.array(names)[order],
                palette=sns.color_palette(CHART_RAMP, len(names)), ax=ax, legend=False)
    ax.set_xlabel(metric.upper())
    ax.set_xlim(0, 1)
    for i, v in enumerate(np.array(values)[order]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    return _finish(fig, title)


def confidence_distribution_plot(confidences, title="Prediction Confidence Distribution"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.histplot(confidences, bins=15, kde=True, color=NEON_MINT, ax=ax)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    return _finish(fig, title)


def learning_curve_plot(train_sizes, train_scores, test_scores, title="Learning Curve"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(train_sizes, np.mean(train_scores, axis=1), "o-", label="Training score", color=NEON_TEAL)
    ax.plot(train_sizes, np.mean(test_scores, axis=1), "o-", label="Validation score", color=NEON_LIME)
    ax.set_xlabel("Training Examples")
    ax.set_ylabel("Score")
    ax.legend(loc="best")
    return _finish(fig, title)


def sentiment_pie(series: pd.Series, title="Sentiment Distribution"):
    counts = series.value_counts()
    colors = [SENTIMENT_COLORS.get(x, NEON_TEAL) for x in counts.index]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", colors=colors,
           startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1})
    ax.axis("equal")
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# Additive, non-Plotly extras: WordCloud + Altair (enterprise UI upgrade).
# These supplement — never replace — the Matplotlib/Seaborn charts above.
# ---------------------------------------------------------------------------

def wordcloud_figure(word_counts: list, title="Word Cloud"):
    """Renders a WordCloud image from a list of (word, count) tuples."""
    from wordcloud import WordCloud

    freqs = dict(word_counts) if word_counts else {"no_data": 1}
    wc = WordCloud(
        width=900, height=420, background_color=None, mode="RGBA",
        colormap="summer", prefer_horizontal=0.92, max_words=80,
    ).generate_from_frequencies(freqs)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return _finish(fig, title)


def altair_distribution_chart(series: pd.Series, title: str, color_hex: str = "#00E68A"):
    """Enterprise-styled Altair bar chart (interactive tooltip) as an
    alternative renderer to the Matplotlib/Seaborn bar_distribution above."""
    import altair as alt

    counts = series.value_counts().reset_index()
    counts.columns = ["label", "count"]
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=color_hex)
        .encode(
            x=alt.X("label:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("count:Q", title="Tickets"),
            tooltip=[alt.Tooltip("label:N", title=title.split()[0]), alt.Tooltip("count:Q", title="Count")],
        )
        .properties(height=320, title=title)
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False, domainColor="#26332E", labelColor="#8CA69C", titleColor="#8CA69C")
        .configure_title(color="#0F1613", fontSize=14, fontWeight="bold", anchor="start")
    )
    return chart


def altair_trend_chart(df: pd.DataFrame, date_col: str, title="Ticket Volume Trend", color_hex="#1FE3C4"):
    """Daily ticket-volume trend line, used on the Analytics page."""
    import altair as alt

    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=[date_col])
    daily = tmp.groupby(tmp[date_col].dt.date).size().reset_index(name="tickets")
    daily.columns = ["date", "tickets"]
    chart = (
        alt.Chart(daily)
        .mark_area(line={"color": color_hex, "strokeWidth": 2},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[alt.GradientStop(color=color_hex, offset=0),
                               alt.GradientStop(color="#ffffff00", offset=1)],
                        x1=1, x2=1, y1=1, y2=0))
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("tickets:Q", title="Tickets / day"),
            tooltip=["date:T", "tickets:Q"],
        )
        .properties(height=280, title=title)
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False, domainColor="#26332E", labelColor="#8CA69C", titleColor="#8CA69C")
        .configure_title(color="#0F1613", fontSize=14, fontWeight="bold", anchor="start")
    )
    return chart
