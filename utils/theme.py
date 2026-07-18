"""
TicketIQ Enterprise Design System
==============================================================================
Centralized theme tokens, CSS injection, and reusable UI component helpers.
Pure Streamlit + CSS/SVG — no extra UI-kit dependencies, so it stays
lightweight and deploys anywhere Streamlit does.

This module is purely presentational. It does not touch ML/NLP logic,
model outputs, or business rules — those live untouched in utils/models.py,
utils/priority_engine.py, utils/nlp_features.py, utils/preprocessing.py,
and utils/analytics.py.
"""

import datetime as _dt

import streamlit as st

# ---------------------------------------------------------------------------
# DESIGN TOKENS — futuristic neon enterprise palette.
# Deliberately excludes blue, violet, purple, and orange. Built from emerald/
# neon green, lime, cyan-teal, mint, charcoal, graphite, and metallic grey.
# Red is kept only for High-priority / Negative-sentiment alerts — a
# universal safety/status signal, not part of the excluded brand hues.
# ---------------------------------------------------------------------------
LIGHT = {
    "primary": "#00A876",       # emerald
    "secondary": "#0FC2A0",     # teal
    "accent": "#12B886",        # aqua-emerald
    "success": "#12B886",       # emerald
    "warning": "#7CB518",       # lime/olive (avoids orange)
    "danger": "#E11D48",        # rose-red (status alert only)
    "bg": "#F5FAF8",            # near-white mint
    "card": "#FFFFFF",
    "sidebar": "#0B120F",       # matte black / charcoal
    "text": "#0B1512",          # charcoal
    "text_secondary": "#5B6B65",  # metallic grey
    "border": "#DCE8E3",        # soft mint-grey
    "sidebar_text": "#DDEDE5",
}

DARK = {
    "primary": "#00E68A",       # neon emerald
    "secondary": "#1FE3C4",     # neon teal / cyan-green
    "accent": "#7CFFCB",        # mint glow
    "success": "#00E68A",
    "warning": "#B6FF3C",       # neon lime (avoids orange)
    "danger": "#FF5C7A",        # neon rose-red (status alert only)
    "bg": "#0A0F0D",            # matte black
    "card": "#121916",          # graphite / dark slate
    "sidebar": "#080C0A",       # charcoal black
    "text": "#EAFBF3",          # near-white mint
    "text_secondary": "#8CA69C",  # metallic grey-green
    "border": "#20302A",        # dark slate border
    "sidebar_text": "#BFE8D8",
}

APP_VERSION = "3.1.0"
PYTHON_VERSION = "3.13.11"
STREAMLIT_VERSION = "1.58.0"

CHARCOAL = "#0A0F0D"        # used for hero base + neon-on-dark contrast
CHARCOAL_TEXT = "#06110C"   # dark text placed on top of bright neon buttons


def get_palette() -> dict:
    return DARK if st.session_state.get("ui_theme") == "dark" else LIGHT


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"



def inject_css():
    p = get_palette()
    st.html(f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}

        :root {{
            --tiq-primary: {p['primary']};
            --tiq-secondary: {p['secondary']};
            --tiq-accent: {p['accent']};
            --tiq-success: {p['success']};
            --tiq-warning: {p['warning']};
            --tiq-danger: {p['danger']};
            --tiq-bg: {p['bg']};
            --tiq-card: {p['card']};
            --tiq-sidebar: {p['sidebar']};
            --tiq-text: {p['text']};
            --tiq-text-secondary: {p['text_secondary']};
            --tiq-border: {p['border']};
            --tiq-glow: {_hex_to_rgba(p['primary'], 0.35)};
            --tiq-glow-soft: {_hex_to_rgba(p['primary'], 0.14)};
        }}

        .stApp {{ background: var(--tiq-bg); }}
        [data-testid="stAppViewContainer"] {{ background: var(--tiq-bg); }}
        [data-testid="stHeader"] {{ background: transparent; }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, var(--tiq-sidebar) 0%, {_hex_to_rgba(p['primary'], 0.05)} 250%) ,
                        var(--tiq-sidebar) !important;
            border-right: 1px solid {_hex_to_rgba(p['primary'], 0.12)};
        }}
        [data-testid="stSidebar"] * {{ color: {p['sidebar_text']}; }}
        [data-testid="stSidebar"] hr {{ border-color: {_hex_to_rgba(p['primary'], 0.12)}; }}

        h1, h2, h3, h4 {{ color: var(--tiq-text); font-weight: 700; letter-spacing: -0.3px; }}
        p, span, label, div {{ color: var(--tiq-text); }}
        .tiq-muted {{ color: var(--tiq-text-secondary) !important; }}

        /* ---- Top bar (glass) ---- */
        .tiq-topbar {{
            display: flex; align-items: center; justify-content: space-between;
            padding: 14px 22px; margin-bottom: 18px; border-radius: 16px;
            background: {_hex_to_rgba(p['card'], 0.72)};
            backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
            border: 1px solid {_hex_to_rgba(p['primary'], 0.16)};
            box-shadow: 0 1px 3px rgba(0,0,0,0.18);
        }}
        .tiq-brand {{ display:flex; align-items:center; gap:12px; }}
        .tiq-logo {{
            width: 40px; height: 40px; border-radius: 11px;
            background: linear-gradient(135deg, var(--tiq-primary), var(--tiq-secondary));
            display:flex; align-items:center; justify-content:center;
            font-size: 20px; box-shadow: 0 0 18px var(--tiq-glow);
        }}
        .tiq-brand-title {{ font-size: 1.15rem; font-weight: 800; color: var(--tiq-text); margin:0; line-height:1.1;}}
        .tiq-brand-sub {{ font-size: 0.75rem; color: var(--tiq-text-secondary); margin:0; }}
        .tiq-topbar-right {{ display:flex; align-items:center; gap: 18px; }}
        .tiq-status-pill {{
            display:flex; align-items:center; gap:6px; font-size:0.78rem; font-weight:600;
            padding: 5px 12px; border-radius:999px; background: {_hex_to_rgba(p['success'], 0.12)};
            color: var(--tiq-success); border: 1px solid {_hex_to_rgba(p['success'], 0.3)};
        }}
        .tiq-status-dot {{ width:7px; height:7px; border-radius:50%; background: var(--tiq-success);
            box-shadow: 0 0 8px var(--tiq-success); animation: tiq-pulse 2s infinite; }}
        @keyframes tiq-pulse {{
            0% {{ box-shadow: 0 0 0 0 {_hex_to_rgba(p['success'], 0.55)}; }}
            70% {{ box-shadow: 0 0 0 6px {_hex_to_rgba(p['success'], 0)}; }}
            100% {{ box-shadow: 0 0 0 0 {_hex_to_rgba(p['success'], 0)}; }}
        }}
        .tiq-date {{ font-size: 0.8rem; color: var(--tiq-text-secondary); }}
        .tiq-avatar {{
            width: 34px; height: 34px; border-radius: 50%;
            background: linear-gradient(135deg, var(--tiq-primary), var(--tiq-secondary));
            display:flex; align-items:center; justify-content:center;
            color: {CHARCOAL_TEXT}; font-weight:700; font-size:0.8rem;
        }}

        /* ---- Hero (neon gradient, luxurious not flashy) ---- */
        .tiq-hero {{
            position: relative; overflow: hidden; border-radius: 20px; padding: 40px 42px;
            margin-bottom: 22px;
            background: linear-gradient(120deg, {CHARCOAL} 0%, {_hex_to_rgba(p['primary'], 0.55)} 60%, {_hex_to_rgba(p['secondary'], 0.55)} 100%),
                        {CHARCOAL};
            border: 1px solid {_hex_to_rgba(p['primary'], 0.25)};
            box-shadow: 0 12px 34px {_hex_to_rgba(p['primary'], 0.22)};
        }}
        .tiq-hero h1 {{ color: #fff; font-size: 2rem; margin: 0 0 8px 0; font-weight: 800; }}
        .tiq-hero p {{ color: rgba(255,255,255,0.86); font-size: 1.02rem; max-width: 620px; margin: 0; line-height: 1.55; }}
        .tiq-hero-badge {{
            display:inline-block; padding: 5px 14px; border-radius:999px; font-size:0.75rem;
            font-weight: 700; background: rgba(255,255,255,0.12); color: var(--tiq-accent); margin-bottom: 14px;
            border: 1px solid {_hex_to_rgba(p['accent'], 0.4)}; letter-spacing: 0.3px;
        }}

        /* ---- KPI cards (glass) ---- */
        .tiq-kpi {{
            background: {_hex_to_rgba(p['card'], 0.78)};
            backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
            border: 1px solid var(--tiq-border); border-radius: 16px;
            padding: 16px 18px; height: 100%; transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
        }}
        .tiq-kpi:hover {{
            transform: translateY(-3px); border-color: {_hex_to_rgba(p['primary'], 0.4)};
            box-shadow: 0 10px 26px {_hex_to_rgba(p['primary'], 0.16)};
        }}
        .tiq-kpi-top {{ display:flex; align-items:center; justify-content:space-between; margin-bottom:10px;}}
        .tiq-kpi-icon {{
            width: 38px; height: 38px; border-radius: 10px; display:flex; align-items:center;
            justify-content:center; font-size: 1.05rem;
        }}
        .tiq-kpi-value {{ font-size: 1.55rem; font-weight: 800; color: var(--tiq-text); line-height:1; margin: 2px 0;}}
        .tiq-kpi-label {{ font-size: 0.78rem; color: var(--tiq-text-secondary); font-weight:600; }}
        .tiq-kpi-trend {{ font-size: 0.72rem; font-weight:700; padding: 2px 8px; border-radius:999px; }}

        /* ---- Generic glass card ---- */
        .tiq-card2 {{
            background: {_hex_to_rgba(p['card'], 0.8)};
            backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
            border: 1px solid var(--tiq-border); border-radius: 16px;
            padding: 20px 22px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.12);
            transition: box-shadow .18s ease, border-color .18s ease;
        }}
        .tiq-card2:hover {{
            box-shadow: 0 8px 22px {_hex_to_rgba(p['primary'], 0.14)};
            border-color: {_hex_to_rgba(p['primary'], 0.3)};
        }}

        /* ---- Badges ---- */
        .tiq-badge {{
            display:inline-block; padding: 4px 13px; border-radius: 999px; font-weight:700;
            font-size: 0.76rem; margin-right: 6px; border: 1px solid transparent;
        }}
        .tiq-b-high {{ background: {_hex_to_rgba(p['danger'], 0.12)}; color: var(--tiq-danger); border-color: {_hex_to_rgba(p['danger'], 0.32)};}}
        .tiq-b-medium {{ background: {_hex_to_rgba(p['warning'], 0.14)}; color: var(--tiq-warning); border-color: {_hex_to_rgba(p['warning'], 0.32)};}}
        .tiq-b-low {{ background: {_hex_to_rgba(p['success'], 0.12)}; color: var(--tiq-success); border-color: {_hex_to_rgba(p['success'], 0.32)};}}
        .tiq-b-pos {{ background: {_hex_to_rgba(p['success'], 0.12)}; color: var(--tiq-success); border-color: {_hex_to_rgba(p['success'], 0.32)};}}
        .tiq-b-neu {{ background: {_hex_to_rgba(p['text_secondary'], 0.14)}; color: var(--tiq-text-secondary); border-color: {_hex_to_rgba(p['text_secondary'], 0.3)};}}
        .tiq-b-neg {{ background: {_hex_to_rgba(p['danger'], 0.12)}; color: var(--tiq-danger); border-color: {_hex_to_rgba(p['danger'], 0.32)};}}
        .tiq-b-ai {{ background: {_hex_to_rgba(p['primary'], 0.12)}; color: var(--tiq-primary); border-color: {_hex_to_rgba(p['primary'], 0.32)};}}

        /* ---- Confidence bar ---- */
        .tiq-conf-track {{ background: var(--tiq-border); border-radius: 999px; height: 8px; width: 100%; overflow:hidden;}}
        .tiq-conf-fill {{
            height: 100%; border-radius: 999px;
            background: linear-gradient(90deg, var(--tiq-primary), var(--tiq-secondary));
            box-shadow: 0 0 8px {_hex_to_rgba(p['primary'], 0.5)};
        }}

        /* ---- Buttons (neon, animated) ---- */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px !important; font-weight: 600 !important;
            border: 1px solid var(--tiq-border) !important;
            transition: all .18s ease !important;
        }}
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
            background: linear-gradient(135deg, var(--tiq-primary), var(--tiq-secondary)) !important;
            color: {CHARCOAL_TEXT} !important;
            border: none !important; box-shadow: 0 4px 16px {_hex_to_rgba(p['primary'], 0.38)} !important;
        }}
        .stButton > button:hover {{
            box-shadow: 0 6px 20px {_hex_to_rgba(p['primary'], 0.28)} !important; transform: translateY(-1px);
        }}
        .stButton > button:active {{ transform: translateY(0px) scale(0.98); }}

        /* ---- Sidebar nav (glass buttons) ---- */
        .tiq-nav-section {{
            font-size: 0.68rem; font-weight: 800; letter-spacing: 1px; text-transform: uppercase;
            color: var(--tiq-text-secondary); margin: 16px 4px 6px 4px;
        }}
        [data-testid="stSidebar"] .stButton > button {{
            background: transparent !important; border: 1px solid transparent !important;
            text-align: left !important; justify-content: flex-start !important;
            box-shadow: none !important; font-weight: 500 !important;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
            background: {_hex_to_rgba(p['primary'], 0.1)} !important;
            border-color: {_hex_to_rgba(p['primary'], 0.25)} !important;
            box-shadow: none !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: {_hex_to_rgba(p['primary'], 0.16)} !important;
            border: 1px solid {_hex_to_rgba(p['primary'], 0.45)} !important;
            color: var(--tiq-primary) !important;
            box-shadow: inset 0 0 0 1px {_hex_to_rgba(p['primary'], 0.1)} !important;
        }}

        /* ---- Empty state ---- */
        .tiq-empty {{
            text-align:center; padding: 46px 24px; border: 1.5px dashed var(--tiq-border);
            border-radius: 18px; background: {_hex_to_rgba(p['card'], 0.6)};
        }}

        /* ---- Footer ---- */
        .tiq-footer {{
            margin-top: 28px; padding: 18px 22px; border-top: 1px solid var(--tiq-border);
            display:flex; justify-content:space-between; align-items:center; flex-wrap: wrap; gap: 8px;
            color: var(--tiq-text-secondary); font-size: 0.78rem;
        }}

        /* ---- Tabs, expanders, metrics (de-default-Streamlit-ify) ---- */
        .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--tiq-border); }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 10px 10px 0 0; padding: 8px 16px; color: var(--tiq-text-secondary);
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--tiq-primary) !important; border-bottom: 2px solid var(--tiq-primary) !important;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid var(--tiq-border) !important; border-radius: 12px !important;
            background: {_hex_to_rgba(p['card'], 0.6)} !important;
        }}
        div[data-testid="stMetric"] {{
            background: {_hex_to_rgba(p['card'], 0.7)};
            backdrop-filter: blur(6px);
            border: 1px solid var(--tiq-border);
            border-radius: 12px; padding: 12px 14px;
        }}

        /* ---- Alerts: neutralize Streamlit's default blue/orange, use glass + neon accent ---- */
        [data-testid="stAlert"], [data-testid="stNotification"] {{
            background: {_hex_to_rgba(p['card'], 0.85)} !important;
            backdrop-filter: blur(8px);
            border: 1px solid var(--tiq-border) !important;
            border-left: 3px solid var(--tiq-primary) !important;
            border-radius: 10px !important;
            color: var(--tiq-text) !important;
        }}
        [data-testid="stAlert"] p, [data-testid="stNotification"] p {{ color: var(--tiq-text) !important; }}
        [data-testid="stAlert"] svg, [data-testid="stNotification"] svg {{ fill: var(--tiq-primary) !important; }}

        /* Hide technical/system chrome from end users */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}

        /* fade-in */
        .tiq-fade {{ animation: tiqFadeIn .35s ease; }}
        @keyframes tiqFadeIn {{ from {{ opacity:0; transform: translateY(4px);}} to {{opacity:1; transform:none;}} }}
        </style>
        """)


def top_bar(active_page_label: str):
    p = get_palette()
    today = _dt.date.today().strftime("%A, %b %d %Y")
    ds = st.session_state.get("dataset")
    model_ready = bool(st.session_state.get("best_model_name"))
    status_text = "AI Engine Ready" if model_ready else ("Data Loaded" if ds is not None else "Awaiting Data")
    st.html(f"""
        <div class="tiq-topbar tiq-fade">
            <div class="tiq-brand">
                <div class="tiq-logo">🎫</div>
                <div>
                    <p class="tiq-brand-title">TicketIQ <span style="font-weight:500;color:var(--tiq-text-secondary);font-size:0.8rem;">Enterprise</span></p>
                    <p class="tiq-brand-sub">AI Support Ticket Intelligence Platform · {active_page_label}</p>
                </div>
            </div>
            <div class="tiq-topbar-right">
                <span class="tiq-status-pill"><span class="tiq-status-dot"></span>{status_text}</span>
                <span class="tiq-date">📅 {today}</span>
                <div class="tiq-avatar">SA</div>
            </div>
        </div>
        """)


def hero(title="🤖 AI Support Ticket Intelligence", subtitle=None, badge_text="ENTERPRISE AI PLATFORM"):
    subtitle = subtitle or (
        "Automatically classify customer support tickets, predict priorities, "
        "analyze customer sentiment, and generate actionable insights using "
        "machine learning — built for support teams that move fast."
    )
    st.html(f"""
        <div class="tiq-hero tiq-fade">
            <span class="tiq-hero-badge">✨ {badge_text}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {hero_illustration_svg()}
        </div>
        """)


def hero_illustration_svg():
    """A small inline SVG motif (chat + ticket + AI spark) positioned as a
    subtle corner illustration — avoids any external image dependency."""
    return """
    <svg width="150" height="150" viewBox="0 0 150 150" style="position:absolute; right:26px; top:18px; opacity:0.9;">
        <circle cx="75" cy="75" r="70" fill="rgba(255,255,255,0.06)"/>
        <rect x="34" y="46" width="62" height="44" rx="10" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.5)" stroke-width="1.5"/>
        <circle cx="52" cy="68" r="3.5" fill="#ffffff"/>
        <circle cx="65" cy="68" r="3.5" fill="#ffffff"/>
        <circle cx="78" cy="68" r="3.5" fill="#ffffff"/>
        <path d="M46 90 L38 100 L58 90 Z" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.5)" stroke-width="1.5"/>
        <rect x="88" y="88" width="34" height="26" rx="5" fill="rgba(20,184,166,0.35)" stroke="rgba(255,255,255,0.6)" stroke-width="1.5"/>
        <circle cx="95" cy="95" r="2" fill="#fff"/>
        <path d="M110 40 l3 7 7 3 -7 3 -3 7 -3 -7 -7 -3 7 -3 Z" fill="#ffffff" opacity="0.85"/>
        <path d="M124 60 l2 5 5 2 -5 2 -2 5 -2 -5 -5 -2 5 -2 Z" fill="#ffffff" opacity="0.6"/>
    </svg>
    """


def empty_state(message: str, cta_label: str = None, icon: str = "📭"):
    st.html(f"""
        <div class="tiq-empty tiq-fade">
            <div style="font-size:2.4rem; margin-bottom:8px;">{icon}</div>
            <p style="font-weight:600; font-size:1rem;">{message}</p>
        </div>
        """)


def kpi_card(icon, label, value, color="primary", trend=None, subtitle=None):
    p = get_palette()
    color_hex = p.get(color, p["primary"])
    trend_html = ""
    if trend is not None:
        up = trend >= 0
        tcolor = p["success"] if up else p["danger"]
        arrow = "▲" if up else "▼"
        trend_html = f'<span class="tiq-kpi-trend" style="background:{tcolor}1A;color:{tcolor};">{arrow} {abs(trend):.1f}%</span>'
    st.html(f"""
        <div class="tiq-kpi tiq-fade">
            <div class="tiq-kpi-top">
                <div class="tiq-kpi-icon" style="background:{color_hex}1A; color:{color_hex};">{icon}</div>
                {trend_html}
            </div>
            <div class="tiq-kpi-value">{value}</div>
            <div class="tiq-kpi-label">{label}</div>
            {f'<div class="tiq-muted" style="font-size:0.72rem;margin-top:2px;">{subtitle}</div>' if subtitle else ''}
        </div>
        """)


def badge_html(text, kind):
    return f'<span class="tiq-badge tiq-b-{kind}">{text}</span>'


def confidence_bar(pct: float):
    pct = max(0, min(100, pct))
    st.html(f"""
        <div class="tiq-conf-track"><div class="tiq-conf-fill" style="width:{pct}%;"></div></div>
        <div class="tiq-muted" style="font-size:0.74rem; margin-top:3px;">{pct:.1f}% confidence</div>
        """)


def status_pill(text: str, kind: str = "success"):
    p = get_palette()
    color = p.get(kind, p["primary"])
    st.html(f"""
        <div style="display:flex;align-items:center;gap:8px;padding:8px 12px;
             border-radius:10px;background:{_hex_to_rgba(color, 0.12)};
             border:1px solid {_hex_to_rgba(color, 0.32)};margin-bottom:8px;">
            <span style="width:7px;height:7px;border-radius:50%;background:{color};
                 box-shadow:0 0 6px {color};"></span>
            <span style="font-size:0.82rem;font-weight:600;color:{color};">{text}</span>
        </div>
        """)


def footer():
    st.html(f"""
        <div class="tiq-footer tiq-fade">
            <div>🎫 <b>TicketIQ</b> v{APP_VERSION} — AI Support Ticket Intelligence Platform</div>
            <div>Python {PYTHON_VERSION} · Streamlit {STREAMLIT_VERSION} · MIT License</div>
            <div>GitHub: your-org/ticketiq-support-ai</div>
        </div>
        """)
