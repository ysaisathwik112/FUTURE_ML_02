"""
Lightweight, dependency-minimal sentiment analysis and keyword extraction.

Sentiment uses a curated lexicon (VADER-style polarity) so the app has no
hard runtime dependency on downloading NLTK corpora on first boot, which is
a common source of deployment failures on Streamlit Cloud / HF Spaces.
"""

import re
from collections import Counter

import numpy as np

from .preprocessing import clean_text, STOPWORDS

POSITIVE_WORDS = {
    "good", "great", "excellent", "happy", "satisfied", "thank", "thanks",
    "awesome", "love", "perfect", "resolved", "helpful", "quick", "amazing",
    "pleased", "appreciate", "wonderful", "smooth", "easy", "fantastic",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "worst", "angry", "frustrated", "furious", "broken",
    "fail", "failed", "failure", "issue", "problem", "error", "crash",
    "unacceptable", "disappointed", "slow", "annoyed", "horrible", "useless",
    "delay", "delayed", "outage", "down", "locked", "overcharged", "fraud",
    "cancel", "complaint", "refund", "unresolved", "waiting", "ignored",
    "poor", "awful", "never", "hate", "wrong", "stuck",
}

INTENSIFIERS = {"very", "extremely", "really", "absolutely", "totally", "completely"}
NEGATIONS = {"not", "no", "never", "n't", "cannot", "cant", "wont", "dont"}


def analyze_sentiment(raw_text: str) -> dict:
    """Rule-based polarity scoring returning label, score in [-1,1], and a
    short natural-language explanation."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {"label": "Neutral", "score": 0.0, "explanation": "No text provided."}

    words = re.findall(r"[a-zA-Z']+", raw_text.lower())
    score = 0.0
    hits_pos, hits_neg = [], []

    for i, w in enumerate(words):
        polarity = 0
        if w in POSITIVE_WORDS:
            polarity = 1
        elif w in NEGATIVE_WORDS:
            polarity = -1
        if polarity == 0:
            continue

        window = words[max(0, i - 2): i]
        if any(n in window for n in NEGATIONS):
            polarity *= -1
        if any(n in window for n in INTENSIFIERS):
            polarity *= 1.5

        score += polarity
        (hits_pos if polarity > 0 else hits_neg).append(w)

    norm = score / max(len(words) ** 0.5, 1)
    norm = float(np.clip(norm, -1, 1))

    if norm > 0.15:
        label = "Positive"
    elif norm < -0.15:
        label = "Negative"
    else:
        label = "Neutral"

    if label == "Negative":
        trigger = hits_neg[:3] if hits_neg else ["overall tone"]
        explanation = f"Negative sentiment detected due to terms like: {', '.join(trigger)}."
    elif label == "Positive":
        trigger = hits_pos[:3] if hits_pos else ["overall tone"]
        explanation = f"Positive sentiment detected due to terms like: {', '.join(trigger)}."
    else:
        explanation = "No strong positive or negative language detected."

    return {"label": label, "score": round(norm, 3), "explanation": explanation}


def extract_keywords(raw_text: str, top_n: int = 8) -> list:
    """Simple frequency + length based keyword ranking on cleaned tokens.
    Works per-ticket (short text) so a full TF-IDF-per-document isn't
    necessary; corpus-level importance is handled separately via the
    vectorizer vocabulary for dashboards."""
    cleaned = clean_text(raw_text)
    tokens = [t for t in cleaned.split() if len(t) > 2]
    if not tokens:
        return []
    counts = Counter(tokens)
    # Score favors slightly longer, repeated, non-generic words.
    scored = {t: c * (1 + min(len(t) / 10, 0.5)) for t, c in counts.items()}
    ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in ranked[:top_n]]


def extract_named_entities(raw_text: str) -> list:
    """Very lightweight capitalized-phrase entity heuristic (avoids a spaCy
    model-download dependency at deploy time). Detects things like product
    names, order numbers, and proper nouns."""
    if not isinstance(raw_text, str):
        return []
    candidates = re.findall(r"\b([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)\b", raw_text)
    candidates = [c for c in candidates if c.lower() not in STOPWORDS and len(c) > 2]
    order_ids = re.findall(r"\b[A-Z0-9]{2,}-?\d{3,}\b", raw_text)
    entities = list(dict.fromkeys(candidates + order_ids))
    return entities[:10]


def top_corpus_keywords(texts, top_n: int = 20):
    """Aggregate keyword frequency across an entire dataset/corpus."""
    counter = Counter()
    for t in texts:
        counter.update(clean_text(t).split())
    return counter.most_common(top_n)
