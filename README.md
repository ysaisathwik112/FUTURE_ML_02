# 🎫 TicketIQ — Enterprise AI Support Ticket Intelligence Platform

A premium, futuristic-neon enterprise AI dashboard that classifies support
tickets by category, assigns an intelligent priority (High/Medium/Low), runs
sentiment analysis, extracts keywords, and generates business analytics.

## v3.1 — Critical Rendering Fix

The previous build had a real, visible bug: the entire CSS theme (and some
card markup) was showing up as raw text on the page instead of being applied
as styling. Root cause: `st.markdown(..., unsafe_allow_html=True)` renders
through Streamlit's Markdown pipeline, which sanitizes and **strips `<style>`
tags while keeping their text content** — so the CSS rules were being dumped
onto the page as visible text instead of being applied. Automated testing
(`AppTest`) didn't catch this because it only checks for Python exceptions,
not what the browser actually renders.

**Fix:** every raw-HTML/CSS injection in the app (`utils/theme.py` and the
handful of custom card components in `pages_content/*.py`) now uses
`st.html()` — the API Streamlit provides specifically for unsanitized raw
HTML/CSS, which correctly preserves `<style>` blocks and arbitrary markup.
Plain Markdown (headers, bullet lists, bold text) is untouched and still uses
`st.markdown()`, since that's the correct tool for actual Markdown content.

This was verified two ways: `AppTest` confirms the 23 raw-HTML snippets are
now registered as distinct `Html` elements (not absorbed into the Markdown
tree), and direct proto inspection confirms the CSS block's `<style>...
</style>` tags are intact and balanced in the emitted element — the necessary
condition for the browser to apply them as a stylesheet instead of text.

## What's New in v3 (Neon Enterprise Theme)

Another UI/UX-only pass — **no ML/NLP logic, model outputs, or business rules
changed**. What changed:

- **New color system**: emerald/neon green, teal, lime, mint, charcoal,
  graphite, and metallic grey — blue, violet, purple, and orange are not used
  anywhere in the UI or charts. (Red is kept only for High-priority/Negative
  alert semantics — a universal safety signal, not one of the excluded hues.)
  Defaults to a dark neon theme; an elegant light mode remains available via
  Settings.
- **Glassmorphism**: translucent, blurred cards/top bar/sidebar buttons with
  soft neon-tinted borders and glow shadows computed dynamically from the
  active theme, not hardcoded.
- **Chart recoloring**: every Matplotlib/Seaborn/Altair/WordCloud chart
  (confusion matrix, heatmaps, bar charts, learning curves, word cloud,
  Altair charts) now draws from the same emerald/teal ramp instead of the
  previous blue/viridis/purple defaults.
- **Streamlit chrome de-defaulted**: tabs, expanders, metrics, and native
  alert boxes (`st.info`/`st.success`/etc., which default to Streamlit's blue)
  are restyled to neutral glass panels with a neon accent border so nothing
  reads as "default Streamlit blue."
- **No technical/debug leakage**: the raw/cleaned ticket text preview on
  Ticket Analysis no longer renders inside a `st.code()` block (which reads
  as source code) — it's now a plain glass card. Dataset-derived insight text
  (executive summary, key insights, recommendations) is now HTML-escaped
  before rendering, since it originates from user-uploaded CSV values.
  Streamlit's default hamburger menu/footer chrome is hidden. The app never
  displayed stack traces, JSON, or raw model internals to begin with — this
  pass audited for and closed the two real gaps (`st.code` blocks and
  unescaped dataset text).

> **Carried over from v2:** the brief's `streamlit==1.58.0` /
> `fastapi==0.115.2` / `starlette==0.47.2` pin is mutually unsatisfiable
> (FastAPI 0.115.2 requires `starlette<0.41.0`). This app has no separate API
> backend, so `requirements.txt` pins Streamlit only.
>
> **Carried over from v1:** preprocessing/sentiment/entities use dependency-free
> equivalents instead of NLTK/spaCy, to keep cold starts reliable on
> Streamlit Cloud / HF Spaces. See `utils/preprocessing.py` and
> `utils/nlp_features.py`.

## Features

- **Dashboard** — hero banner, KPI cards (tickets, priority mix, accuracy,
  response time, sentiment, resolution time), executive summary
- **Upload Ticket** — CSV upload or synthetic sample dataset, plus full
  validation (missing values, duplicates, dtypes, class distribution)
- **Ticket Analysis** — explainable text preprocessing + TF-IDF/keyword
  feature engineering
- **Predictions** — Single Ticket (premium AI result cards), Batch (CSV,
  vectorized), and the Priority Engine explainer, all in one tabbed page
- **Analytics** — business dashboard (Matplotlib/Seaborn + Altair + WordCloud),
  performance metrics, sentiment analysis, model training, and model
  comparison, all in one tabbed page
- **Insights** — dedicated AI insights panel (executive summary,
  recommendations)
- **Reports** — CSV downloads plus a generated plain-text executive report
- **History** — session log of every single/batch prediction run
- **Settings** — light/dark theme toggle, cache controls, model defaults
- **About** — platform overview and version info

## Tech Stack

Python 3.13.11 · Streamlit 1.58.0 · scikit-learn · NumPy ·
Pandas · Matplotlib · Seaborn · Altair · WordCloud · Joblib

## Project Structure

```
support-ai/
├── app.py                      # Shell: page config, session state, nav, top bar, footer
├── pages_content/               # Page render functions, one module per section
│   ├── home.py                  # Dashboard (hero + KPI cards)
│   ├── data_pages.py            # Upload Ticket (Upload + Validation tabs)
│   ├── nlp_pages.py              # Ticket Analysis (Preprocessing + Feature Eng. tabs)
│   ├── model_pages.py            # Model Training + Comparison (under Analytics)
│   ├── prediction_pages.py       # Predictions (Single/Batch/Priority) + Sentiment
│   ├── dashboard_pages.py        # Business Dashboard, Performance, Reports, About
│   ├── insights_page.py          # Insights
│   ├── history_page.py           # History (+ log_prediction helper)
│   └── settings_page.py          # Settings
├── utils/                       # Core logic (ML/NLP — unchanged business logic)
│   ├── preprocessing.py
│   ├── nlp_features.py
│   ├── priority_engine.py
│   ├── models.py
│   ├── viz.py                    # Matplotlib/Seaborn + Altair + WordCloud charts
│   ├── theme.py                  # NEW: design system (CSS, cards, badges, hero)
│   ├── data_utils.py
│   └── analytics.py
├── requirements.txt
├── runtime.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

No dataset? Go to **Upload Ticket** → click **"Use sample dataset"** to
generate a realistic synthetic ticket dataset instantly.

## Deploy

**Streamlit Community Cloud** — push to GitHub, then on
[share.streamlit.io](https://share.streamlit.io) create a new app pointing at
`app.py`. `requirements.txt` and `runtime.txt` are read automatically.

**Hugging Face Spaces** — create a Space with SDK **Streamlit**, upload this
folder (or push via git) with `app.py` at the repo root.

**Render / Railway / AWS EC2** — any platform that can run
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0` will work;
install from `requirements.txt` first.

## Performance Notes

- Model and vectorizer objects are cached via `@st.cache_resource` /
  `@st.cache_data` so repeated interactions don't retrain or reload from disk.
- Batch prediction vectorizes and predicts on the **entire** CSV in one call
  (no per-row Python loop through the model), keeping 100-ticket batches
  comfortably under 3 seconds on typical hardware.
- TF-IDF vocabulary is capped (6,000 features, 1–2 grams) to bound memory and
  inference latency.
- Sentiment analysis and the priority engine are pure-Python/NumPy rule
  evaluations — no model inference required, so they add negligible latency.

## Testing

This build was verified with Streamlit's official `AppTest` framework: every
sidebar page was exercised programmatically (dataset load → model training →
single prediction → batch prediction → history → reports → insights →
analytics → dashboard) with zero uncaught exceptions.

## License

MIT — see [LICENSE](LICENSE).
