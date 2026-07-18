"""
Text preprocessing utilities for the Support Ticket Classification System.
All functions are vectorized / list-comprehension based for speed and
designed to run without network access at inference time (no NLTK downloads
required beyond the ones bundled/cached at first run).
"""

import re
import string
import unicodedata
from functools import lru_cache

import numpy as np

# ---------------------------------------------------------------------------
# Lightweight stopword list (avoids a hard runtime dependency on NLTK corpora
# being downloaded in restricted/offline deployment environments such as
# Streamlit Community Cloud or Hugging Face Spaces).
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "did", "do", "does", "doing",
    "don", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "s", "same", "she", "should", "so", "some", "such", "t", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "you", "your", "yours", "yourself", "yourselves", "hi",
    "hello", "dear", "team", "please", "regards", "thanks", "thank",
}

# Small hand-built suffix-stripping stemmer (Porter-lite) so the app has zero
# hard dependency on nltk data downloads at runtime.
_SUFFIXES = ["ational", "tional", "ization", "ing", "edly", "edness", "ed", "ies",
             "ied", "ies", "es", "s", "ly", "ment", "ness", "able", "ible"]


def simple_stem(word: str) -> str:
    for suf in sorted(_SUFFIXES, key=len, reverse=True):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


# Very small lemma lookup for common ticket vocabulary; falls back to stemming.
_LEMMA_MAP = {
    "issues": "issue", "problems": "problem", "errors": "error", "failing": "fail",
    "failed": "fail", "fails": "fail", "crashing": "crash", "crashed": "crash",
    "charged": "charge", "charges": "charge", "charging": "charge",
    "cancelled": "cancel", "cancelling": "cancel", "refunded": "refund",
    "refunding": "refund", "billed": "bill", "billing": "bill",
    "logging": "login", "logged": "login", "accessing": "access",
    "accessed": "access", "requesting": "request", "requested": "request",
    "shipped": "ship", "shipping": "ship", "delivered": "deliver",
    "delivering": "deliver", "delayed": "delay", "delaying": "delay",
}


def lemmatize_word(word: str) -> str:
    return _LEMMA_MAP.get(word, word)


HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"http[s]?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
NUMBER_RE = re.compile(r"\d+")
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "]+",
    flags=re.UNICODE,
)
PUNCT_TABLE = str.maketrans("", "", string.punctuation)
WHITESPACE_RE = re.compile(r"\s+")

# Urgency / escalation keyword lexicon used later by the priority engine too.
URGENCY_KEYWORDS = {
    "urgent", "asap", "immediately", "critical", "emergency", "down", "outage",
    "broken", "failure", "failed", "not working", "cannot access", "locked out",
    "data loss", "security breach", "hacked", "unauthorized", "overcharged",
    "double charged", "fraud", "escalate", "angry", "furious", "unacceptable",
    "cancel my account", "legal action", "refund now", "production down",
}


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Full cleaning pipeline: html -> url -> email -> emoji -> lower ->
    punctuation -> numbers -> whitespace -> stopwords."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = text.lower()
    text = NUMBER_RE.sub(" ", text)
    text = text.translate(PUNCT_TABLE)
    text = WHITESPACE_RE.sub(" ", text).strip()

    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [lemmatize_word(t) for t in tokens]
    return " ".join(tokens)


def tokenize(text: str):
    return text.split() if isinstance(text, str) else []


def text_stats(raw_text: str) -> dict:
    """Word/char/sentence counts computed on the RAW (uncleaned) text so the
    stats reflect what the customer actually typed."""
    if not isinstance(raw_text, str):
        raw_text = ""
    words = raw_text.split()
    sentences = re.split(r"[.!?]+", raw_text)
    sentences = [s for s in sentences if s.strip()]
    return {
        "char_count": len(raw_text),
        "word_count": len(words),
        "sentence_count": max(len(sentences), 1 if raw_text.strip() else 0),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
    }


def count_urgency_keywords(raw_text: str) -> list:
    if not isinstance(raw_text, str):
        return []
    low = raw_text.lower()
    return [kw for kw in URGENCY_KEYWORDS if kw in low]


PREPROCESSING_STEPS_EXPLAINED = [
    ("Lowercasing", "Converts all characters to lowercase so 'Refund' and 'refund' are treated identically."),
    ("HTML Removal", "Strips HTML tags that may be present from web-form or email-sourced tickets."),
    ("URL Removal", "Removes links, since URLs add noise and rarely help category prediction."),
    ("Email Removal", "Removes email addresses to reduce noise and protect PII in downstream text features."),
    ("Number Removal", "Strips digits; numeric tokens (order IDs, amounts) are captured separately as features instead."),
    ("Emoji Removal", "Removes emoji characters before vectorization (sentiment is captured separately)."),
    ("Punctuation Removal", "Removes punctuation marks to normalize tokens for the vectorizer."),
    ("Stopword Removal", "Removes very common low-signal words (the, is, and, ...)."),
    ("Tokenization", "Splits cleaned text into individual word tokens."),
    ("Lemmatization", "Maps inflected words to a common base form (e.g. 'failing' -> 'fail')."),
    ("Whitespace Normalization", "Collapses repeated spaces/newlines into single spaces."),
    ("Text Length Features", "Computes character, word, and sentence counts as auxiliary numeric features."),
    ("TF-IDF Vectorization", "Converts cleaned text into weighted term-frequency vectors for the ML models."),
    ("N-gram Features", "Includes unigrams and bigrams so short phrases like 'payment failed' are captured."),
]
