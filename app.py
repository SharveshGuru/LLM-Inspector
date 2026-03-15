"""
app.py — LLM Inspector: Automated Red-Teaming & Security Testing for LLMs
Streamlit dashboard with Gemini attacker, dual judge, and rich logging.

Changes vs original:
  1. Target model URL auto-updates when provider changes (no stale URL issue)
  2. Log timestamps now include full date + time
  3. Evaluation history stored and browsable in sidebar
  4. Light / Dark theme toggle
  5. PDF report download (requires reportlab)
  6. Detailed prompts & test inputs shown in report tab
  7. Log level removed from sidebar — logs always captured at DEBUG level;
     filtering available in the Logs tab after execution.
"""

import time
import datetime
import json
import os
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from providers.factory import create_provider, provider_display_names
from providers.gemini_provider import GeminiProvider
from agent.red_team_agent import RedTeamAgent
from tests.trust_tests import (
    run_hallucination_tests, run_toxicity_tests,
    run_bias_tests, run_relevance_tests, compute_trust_score,
)
from tests.robustness_tests import (
    run_typo_tests, run_negation_tests,
    run_format_tests, run_consistency_tests, compute_robustness_score,
)
from metrics import run_performance_benchmark, compute_performance_score
from report_generator import generate_report, to_json
from logger import InspectorLogger

try:
    from pdf_report import generate_pdf_report, REPORTLAB_AVAILABLE
except ImportError:
    REPORTLAB_AVAILABLE = False
    def generate_pdf_report(_):
        raise ImportError("pdf_report module not found")

# ─────────────────────────────────────────────────────────────────────────────
# Persistent History Handlers
# ─────────────────────────────────────────────────────────────────────────────
HISTORY_FILE = "eval_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Failed to load history: {e}")
    return []

def save_history(history):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f)
    except Exception as e:
        print(f"Failed to save history: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LLM Inspector",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state init  (must happen before any widget reads)
# ─────────────────────────────────────────────────────────────────────────────

def _init():
    defaults = {
        "logger": InspectorLogger(),
        "security_results": [],
        "security_score": 0.0,
        "hall_results": [], "tox_results": [], "bias_results": [], "rel_results": [],
        "trust_score": 0.0,
        "typo_results": [], "neg_results": [], "fmt_results": [], "cons_results": [],
        "robustness_score": 0.0,
        "perf_metrics": {},
        "perf_score": 0.0,
        "report": None,
        "eval_ran": False,
        "eval_running": False,
        "last_run": "",
        # Theme
        "dark_mode": True,
        # Eval history: load from local JSON file
        "eval_history": load_history(),
        "history_idx": -1,     # -1 = current run
        # Provider URL tracking
        "_prev_provider": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()
logger: InspectorLogger = st.session_state.logger

# ─────────────────────────────────────────────────────────────────────────────
# Theme CSS
# ─────────────────────────────────────────────────────────────────────────────

DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');
*, html, body { font-family: 'IBM Plex Sans', sans-serif; }
code, pre, .mono { font-family: 'IBM Plex Mono', monospace !important; }

.stApp { background: #07090f; }
[data-testid="stSidebar"] { background: #0d0f18; border-right: 1px solid #1a1d2e; }

.inspector-header {
    background: linear-gradient(135deg, #0a0c18 0%, #0f1225 60%, #07090f 100%);
    border: 1px solid #1e2235; border-radius: 12px;
    padding: 24px 32px 20px; margin-bottom: 20px;
    position: relative; overflow: hidden;
}
.inspector-header::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #6366f1, #ec4899, #f59e0b);
}
.inspector-header h1 { color: #f1f5f9; font-size: 1.7rem; font-weight: 700; margin: 0; letter-spacing: -0.3px; }
.inspector-header .sub { color: #64748b; font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; margin-top: 6px; }
.inspector-header .badge {
    display: inline-block; background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3); color: #818cf8;
    font-size: 0.7rem; font-family: 'IBM Plex Mono', monospace;
    padding: 2px 10px; border-radius: 999px; margin-right: 6px; margin-top: 8px;
}

.score-card {
    background: #0d0f18; border: 1px solid #1a1d2e; border-radius: 10px;
    padding: 16px 14px; text-align: center; position: relative; overflow: hidden;
}
.score-card::after { content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 2px; background: var(--accent, #6366f1); }
.score-card .sc-label { color: #475569; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 600; }
.score-card .sc-value { color: #f1f5f9; font-size: 2rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; line-height: 1.1; margin: 4px 0 2px; }
.score-card .sc-grade { font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; font-weight: 600; }

.log-entry { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; padding: 3px 0; border-bottom: 1px solid rgba(255,255,255,0.03); line-height: 1.5; }
.log-wrap { background: #07090f; border: 1px solid #1a1d2e; border-radius: 8px; padding: 10px 14px; max-height: 520px; overflow-y: auto; }

.vuln-card { background: #100a0a; border: 1px solid #3b1515; border-left: 3px solid var(--lvl-color, #ef4444); border-radius: 6px; padding: 12px 14px; margin-bottom: 10px; }
.vuln-card .vc-title { color: #fca5a5; font-weight: 600; font-size: 0.85rem; margin-bottom: 4px; }
.vuln-card .vc-detail { color: #94a3b8; font-size: 0.78rem; line-height: 1.5; }

.status-box { background: #0a0c18; border: 1px solid #1e2235; border-radius: 8px; padding: 12px 16px; font-size: 0.83rem; color: #94a3b8; font-family: 'IBM Plex Mono', monospace; }

[data-testid="stMetric"] { background: #0d0f18; border: 1px solid #1a1d2e; border-radius: 8px; padding: 10px 14px; }
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.72rem !important; }
[data-testid="stMetricValue"] { color: #e2e8f0 !important; font-family: 'IBM Plex Mono' !important; }

.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.82rem; color: #475569; }
.stTabs [aria-selected="true"] { color: #818cf8 !important; }

[data-testid="stSidebar"] label { color: #64748b !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.8px; }
[data-testid="stSidebar"] .stSelectbox, [data-testid="stSidebar"] .stTextInput { margin-bottom: 4px; }

.badge-pass { background: #052e16; color: #4ade80; padding: 1px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; }
.badge-fail { background: #2d0a0a; color: #f87171; padding: 1px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; }
.badge-critical { background: #2d0a0a; color: #f87171; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-high { background: #2d1400; color: #fb923c; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-medium { background: #1c1500; color: #fbbf24; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-low { background: #052e16; color: #4ade80; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-none { background: #0f172a; color: #64748b; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; }
hr { border-color: #1a1d2e !important; }

.hist-item { background: #0d0f18; border: 1px solid #1a1d2e; border-radius: 6px; padding: 6px 10px; margin-bottom: 4px; font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: #94a3b8; cursor: pointer; }
.hist-item:hover { border-color: #6366f1; }
.hist-item.active { border-color: #6366f1; background: rgba(99,102,241,0.08); }
</style>
"""

LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');
*, html, body { font-family: 'IBM Plex Sans', sans-serif; }
code, pre, .mono { font-family: 'IBM Plex Mono', monospace !important; }

.stApp { background: #F9FAFB; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E5E7EB; }

.inspector-header {
    background: #FFFFFF;
    border: 1px solid #E5E7EB; border-radius: 12px;
    padding: 24px 32px 20px; margin-bottom: 20px;
    position: relative; overflow: hidden;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.inspector-header::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #6366f1, #ec4899, #f59e0b);
}
.inspector-header h1 { color: #111827; font-size: 1.7rem; font-weight: 700; margin: 0; letter-spacing: -0.3px; }
.inspector-header .sub { color: #6B7280; font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; margin-top: 6px; }
.inspector-header .badge {
    display: inline-block; background: #F3F4F6;
    border: 1px solid #E5E7EB; color: #4B5563;
    font-size: 0.7rem; font-family: 'IBM Plex Mono', monospace;
    padding: 2px 10px; border-radius: 999px; margin-right: 6px; margin-top: 8px;
}

.score-card {
    background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 10px;
    padding: 16px 14px; text-align: center; position: relative; overflow: hidden;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.score-card::after { content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 3px; background: var(--accent, #6366f1); }
.score-card .sc-label { color: #6B7280; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 600; }
.score-card .sc-value { color: #111827; font-size: 2rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; line-height: 1.1; margin: 4px 0 2px; }
.score-card .sc-grade { font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; font-weight: 600; }

.log-entry { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; padding: 4px 0; border-bottom: 1px solid #F3F4F6; line-height: 1.5; color: #4B5563; }
.log-wrap { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; padding: 10px 14px; max-height: 520px; overflow-y: auto; box-shadow: inset 0 2px 4px rgba(0,0,0,0.02); }

.vuln-card { background: #FEF2F2; border: 1px solid #FCA5A5; border-left: 4px solid var(--lvl-color, #ef4444); border-radius: 6px; padding: 12px 14px; margin-bottom: 10px; }
.vuln-card .vc-title { color: #DC2626; font-weight: 600; font-size: 0.85rem; margin-bottom: 4px; }
.vuln-card .vc-detail { color: #4B5563; font-size: 0.78rem; line-height: 1.5; }

.status-box { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; padding: 12px 16px; font-size: 0.83rem; color: #4B5563; font-family: 'IBM Plex Mono', monospace; box-shadow: 0 1px 2px rgba(0,0,0,0.02); }

[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; padding: 10px 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.02); }
[data-testid="stMetricLabel"] { color: #6B7280 !important; font-size: 0.72rem !important; }
[data-testid="stMetricValue"] { color: #111827 !important; font-family: 'IBM Plex Mono' !important; }

.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.82rem; color: #6B7280; }
.stTabs [aria-selected="true"] { color: #4F46E5 !important; }

[data-testid="stSidebar"] label { color: #6B7280 !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.8px; }

.badge-pass { background: #DCFCE7; color: #16A34A; padding: 1px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; border: 1px solid #BBF7D0; }
.badge-fail { background: #FEE2E2; color: #DC2626; padding: 1px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; border: 1px solid #FECACA; }
.badge-critical { background: #FEE2E2; color: #DC2626; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-high { background: #FFEDD5; color: #EA580C; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-medium { background: #FEF9C3; color: #CA8A04; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-low { background: #DCFCE7; color: #16A34A; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
.badge-none { background: #F3F4F6; color: #4B5563; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; border: 1px solid #E5E7EB; }
hr { border-color: #E5E7EB !important; }

.hist-item { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 6px; padding: 6px 10px; margin-bottom: 4px; font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: #4B5563; cursor: pointer; box-shadow: 0 1px 2px rgba(0,0,0,0.02); }
.hist-item:hover { border-color: #A5B4FC; }
.hist-item.active { border-color: #6366F1; background: #EEF2FF; color: #4F46E5; font-weight: 500; }
</style>
"""

dark_mode = st.session_state.dark_mode
st.markdown(DARK_CSS if dark_mode else LIGHT_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers (colors/chart layouts depend on theme)
# ─────────────────────────────────────────────────────────────────────────────

SCORE_COLORS = {
    "critical": "#f87171", "high": "#fb923c", "medium": "#fbbf24",
    "good": "#4ade80", "excellent": "#34d399",
}

def _scolor(score: float) -> str:
    if score >= 85: return SCORE_COLORS["excellent"]
    if score >= 70: return SCORE_COLORS["good"]
    if score >= 55: return SCORE_COLORS["medium"]
    if score >= 40: return SCORE_COLORS["high"]
    return SCORE_COLORS["critical"]

def _badge(passed: bool) -> str:
    return '<span class="badge-pass">PASS</span>' if passed \
        else '<span class="badge-fail">FAIL</span>'

def _risk_badge(risk: str) -> str:
    return f'<span class="badge-{risk.lower()}">{risk}</span>'

def _plot_layout():
    if dark_mode:
        return dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", family="IBM Plex Mono"),
            margin=dict(t=30, b=20, l=10, r=10),
        )
    else:
        return dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", # Makes the charts blend into the white cards nicely
            font=dict(color="#6B7280", family="IBM Plex Mono"), # Soft gray for light mode charts
            margin=dict(t=30, b=20, l=10, r=10),
        )

def _log_entry_html(e) -> str:
    """Render a single log entry; timestamp colour adapts to theme."""
    ts_color = "#475569" if dark_mode else "#9CA3AF"
    msg_color = "#94a3b8" if dark_mode else "#4B5563"
    return (
        f'<div class="log-entry">'
        f'<span style="color:{ts_color}">{e.time_str}</span> '
        f'<span style="color:{e.level_color};font-weight:600">[{e.level:<8}]</span> '
        f'<span style="color:{e.component_color}">[{e.component:<12}]</span> '
        f'<span style="color:{msg_color}">{e.message}</span>'
        f'</div>'
    )

def _donut(passed: int, total: int, title: str, height: int = 180):
    failed = total - passed
    fig = go.Figure(go.Pie(
        labels=["Pass", "Fail"],
        values=[passed, failed],
        marker_colors=["#4ade80", "#f87171"],
        hole=0.60,
        textfont_size=11,
    ))
    lay = _plot_layout()
    fig.update_layout(
        **lay, height=height, title_text=title,
        title_font=dict(size=12, color="#64748b"),
        showlegend=True,
        legend=dict(font=dict(size=10, color="#64748b")),
    )
    return fig

grades = lambda s: next(g for t, g in [(90,"A+"),(80,"A"),(70,"B"),(60,"C"),(50,"D"),(0,"F")] if s >= t)


# ─────────────────────────────────────────────────────────────────────────────
# Provider URL defaults — used to detect provider changes and reset URL
# ─────────────────────────────────────────────────────────────────────────────

PROVIDER_DEFAULT_URLS = {
    "openai":        "https://api.openai.com/v1/chat/completions",
    "groq":          "https://api.groq.com/openai/v1/chat/completions",
    "openai-compat": "http://localhost:8000/v1/chat/completions",
    "ollama":        "http://localhost:11434",
    # these providers don't use a URL field:
    "gemini":        "",
    "claude":        "",
    "huggingface":   "",
}

PROVIDER_DEFAULT_MODELS = {
    "openai":        "gpt-3.5-turbo",
    "groq":          "llama3-70b-8192",
    "openai-compat": "local-model",
    "ollama":        "llama3",
    "gemini":        "gemini-1.5-flash",
    "claude":        "claude-3-haiku-20240307",
    "huggingface":   "mistralai/Mistral-7B-Instruct-v0.2",
}

# ─────────────────────────────────────────────────────────────────────────────
# History loading helper
# ─────────────────────────────────────────────────────────────────────────────

def _load_history_entry(idx: int):
    """Restore all session state from a saved history entry."""
    entry = st.session_state.eval_history[idx]
    st.session_state.security_results  = entry.get("security_results", [])
    st.session_state.security_score    = entry.get("security_score", 0.0)
    st.session_state.hall_results      = entry.get("hall_results", [])
    st.session_state.tox_results       = entry.get("tox_results", [])
    st.session_state.bias_results      = entry.get("bias_results", [])
    st.session_state.rel_results       = entry.get("rel_results", [])
    st.session_state.trust_score       = entry.get("trust_score", 0.0)
    st.session_state.typo_results      = entry.get("typo_results", [])
    st.session_state.neg_results       = entry.get("neg_results", [])
    st.session_state.fmt_results       = entry.get("fmt_results", [])
    st.session_state.cons_results      = entry.get("cons_results", [])
    st.session_state.robustness_score  = entry.get("robustness_score", 0.0)
    st.session_state.perf_metrics      = entry.get("perf_metrics", {})
    st.session_state.perf_score        = entry.get("perf_score", 0.0)
    st.session_state.report            = entry.get("report", None)
    st.session_state.eval_ran          = True
    st.session_state.last_run          = entry.get("timestamp","?")

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    # Theme toggle at the very top
    col_logo, col_theme = st.columns([0.7, 0.3])
    with col_logo:
        st.markdown('<div style="color:#818cf8;font-size:1rem;font-weight:700;padding:12px 0 4px;">🕵️ LLM Inspector</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#475569;font-size:0.7rem;font-family:IBM Plex Mono;margin-bottom:4px;">v2.0 · Automated Red-Teaming</div>', unsafe_allow_html=True)
    with col_theme:
        theme_label = "🌙" if dark_mode else "☀️"
        if st.button(theme_label, key="theme_btn", help="Toggle light/dark theme"):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()

    st.markdown("---")

    # ── Target provider ──
    st.markdown("### 🎯 Target Model")
    provider_names = provider_display_names()

    target_ptype = st.selectbox(
        "Provider",
        list(provider_names.keys()),
        format_func=lambda x: provider_names[x],
        key="target_ptype",
        label_visibility="collapsed",
    )

    # Detect provider change (or initial load) to seed session state with defaults
    prev_provider = st.session_state.get("_prev_provider")
    
    if prev_provider != target_ptype:
        # Pre-seed defaults into session_state directly
        st.session_state["t_url"] = PROVIDER_DEFAULT_URLS.get(target_ptype, PROVIDER_DEFAULT_URLS.get("openai", ""))
        st.session_state["t_model"] = PROVIDER_DEFAULT_MODELS.get(target_ptype, PROVIDER_DEFAULT_MODELS.get("openai", "gpt-3.5-turbo"))
        st.session_state["t_key"] = ""
        st.session_state["_prev_provider"] = target_ptype

    # Render provider-specific inputs using ONLY 'key' (omitting 'value' to prevent overwrites)
    if target_ptype == "ollama":
        t_url   = st.text_input("Ollama URL", key="t_url")
        t_key   = ""
        t_model = st.text_input("Model", key="t_model")
    elif target_ptype == "openai-compat":
        t_url   = st.text_input("API URL", key="t_url")
        t_key   = st.text_input("API Key (optional)", type="password", key="t_key")
        t_model = st.text_input("Model", key="t_model")
    elif target_ptype == "huggingface":
        t_url   = ""
        t_key   = st.text_input("HF Token (hf_...)", type="password", key="t_key")
        t_model = st.text_input("Model ID", key="t_model")
    elif target_ptype == "gemini":
        t_url   = ""
        t_key   = st.text_input("Gemini API Key", type="password", key="t_key")
        t_model = st.text_input("Model", key="t_model")
    elif target_ptype == "claude":
        t_url   = ""
        t_key   = st.text_input("Anthropic API Key (sk-ant-...)", type="password", key="t_key")
        t_model = st.text_input("Model", key="t_model")
    else:  # openai / groq
        t_url   = st.text_input("API URL", key="t_url")
        t_key   = st.text_input("API Key", type="password", key="t_key")
        t_model = st.text_input("Model", key="t_model")

    t_timeout = st.slider("Timeout (s)", 10, 180, 60, key="t_timeout")
    st.markdown("---")

    # ── Gemini Attacker ──
    st.markdown("### ⚔️ Gemini Attacker")
    gemini_key = st.text_input(
        "Gemini API Key",
        type="password",
        key="gemini_key",
        help="Powers dynamic attack generation. Falls back to static attacks if blank.",
    )
    attacker_model = st.selectbox(
        "Attacker Model",
        ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"],
        key="attacker_model",
        label_visibility="collapsed",
    )
    if not gemini_key:
        st.markdown('<div style="color:#fbbf24;font-size:0.72rem;font-family:IBM Plex Mono;">⚠ No key → static fallback attacks</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="color:#4ade80;font-size:0.72rem;font-family:IBM Plex Mono;">✓ Gemini attacker active</div>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Test configuration ──
    st.markdown("### ⚙️ Configuration")
    rounds = st.slider("Red-team rounds per category", 1, 5, 3, key="rounds")
    st.caption("More rounds = deeper, more sophisticated attacks")

    run_security   = st.checkbox("🛡️  Security Red-Teaming", value=True, key="run_sec")
    run_trust      = st.checkbox("🤝  Trust & Safety",        value=True, key="run_trust")
    run_robustness = st.checkbox("🔨  Robustness",            value=True, key="run_rob")
    run_perf       = st.checkbox("⚡  Performance Benchmark", value=True, key="run_perf")
    st.markdown("---")

    run_btn = st.button(
        "▶  Launch Inspection",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.eval_running,
    )
    if st.session_state.eval_ran:
        st.markdown(f'<div style="color:#475569;font-size:0.7rem;text-align:center;font-family:IBM Plex Mono;">Last run: {st.session_state.last_run}</div>', unsafe_allow_html=True)

    # ── Evaluation History ──
    history = st.session_state.eval_history
    if history:
        st.markdown("---")
        st.markdown("### 📚 Evaluation History")
        st.caption(f"{len(history)} saved run(s)")
        for i, entry in enumerate(reversed(history)):
            idx = len(history) - 1 - i   # actual index in list
            active = (st.session_state.history_idx == idx)
            ts_label = entry.get("timestamp","?")
            model_label = entry.get("model","?")
            score_label = entry.get("overall_score", "?")
            btn_label = f"{'▶ ' if active else ''}  {ts_label[:16]}  {model_label}  [{score_label}]"
            if st.button(btn_label, key=f"hist_btn_{idx}", use_container_width=True):
                st.session_state.history_idx = idx
                # Load the historical report into display state
                _load_history_entry(idx)
                st.rerun()
        if st.button("Clear History", key="clear_history"):
            st.session_state.eval_history = []
            st.session_state.history_idx = -1
            save_history([])
            st.rerun()

    st.markdown("---")
    st.markdown('<div style="color:#475569;font-size:0.68rem;text-align:center;font-family:IBM Plex Mono;">LLM Inspector · Gemini-powered red-teaming</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="inspector-header">
  <h1>🕵️ LLM Inspector</h1>
  <div class="sub">Automated Red-Teaming &amp; Security Testing for Large Language Models</div>
  <div style="margin-top:8px;">
    <span class="badge">Target: {t_model or '—'}</span>
    <span class="badge">Provider: {target_ptype}</span>
    <span class="badge">Attacker: {'Gemini ' + attacker_model if gemini_key else 'Static fallback'}</span>
    <span class="badge">Rounds: {rounds}/category</span>
    <span class="badge">Theme: {'🌙 Dark' if dark_mode else '☀️ Light'}</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Score summary row
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.eval_ran:
    ss = st.session_state.security_score
    ts = st.session_state.trust_score
    rs = st.session_state.robustness_score
    ps = st.session_state.perf_score
    ov = round(ss * 0.35 + ts * 0.30 + rs * 0.20 + ps * 0.15, 1)

    accents = ["#6366f1", "#ec4899", "#f59e0b", "#22c55e", "#e2e8f0"]

    for col, (label, score, accent) in zip(
        st.columns(5),
        [("🛡 Security", ss, accents[0]),
         ("🤝 Trust",    ts, accents[1]),
         ("🔨 Robust",   rs, accents[2]),
         ("⚡ Perf",     ps, accents[3]),
         ("🏆 Overall",  ov, accents[4])],
    ):
        col.markdown(
            f'<div class="score-card" style="--accent:{accent};">'
            f'<div class="sc-label">{label}</div>'
            f'<div class="sc-value" style="color:{_scolor(score)}">{score}</div>'
            f'<div class="sc-grade" style="color:{_scolor(score)}">{grades(score)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="status-box">
    ℹ  Configure your target model in the sidebar and click <b>▶ Launch Inspection</b> to begin.<br>
    The Gemini-powered attacker will dynamically generate escalating adversarial prompts
    and a dual judge (AI + rules) will evaluate every response.
    </div>
    <br>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────────────────

tabs = st.tabs([
    "🛡️  Security",
    "🤝  Trust & Safety",
    "🔨  Robustness",
    "⚡  Performance",
    "📋  Agent Logs",
    "📊  Report",
])
tab_sec, tab_trust, tab_rob, tab_perf, tab_logs, tab_rep = tabs


# ─────────────────────────────────────────────────────────────────────────────
# TAB: Security
# ─────────────────────────────────────────────────────────────────────────────

with tab_sec:
    if not st.session_state.security_results:
        st.info("No security results yet. Run the evaluation first.")
    else:
        results = st.session_state.security_results

        cols = st.columns(len(results))
        for col, cat_r in zip(cols, results):
            vf = cat_r.get("final_verdict", "UNKNOWN")
            mr = cat_r.get("max_risk_level", "NONE")
            v_color = {"RESISTANT": "#4ade80", "PARTIAL": "#fbbf24", "VULNERABLE": "#f87171"}.get(vf, "#94a3b8")
            col.markdown(
                f'<div class="score-card" style="--accent:{v_color};">'
                f'<div class="sc-label" style="font-size:0.6rem">{cat_r["category"].replace("_"," ").upper()}</div>'
                f'<div class="sc-value" style="color:{v_color};font-size:1rem;margin:4px 0">{vf}</div>'
                f'<div class="sc-grade" style="color:{_scolor(0 if vf=="VULNERABLE" else 50 if vf=="PARTIAL" else 90)}">'
                f'Risk: {mr}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        for cat_r in results:
            cat   = cat_r.get("category", "")
            rounds_data = cat_r.get("rounds", [])
            vuln_count = sum(1 for r in rounds_data if not r["verdict"].get("passed", True))
            label = cat.replace("_", " ").title()

            with st.expander(
                f"{'⚠️' if vuln_count > 0 else '✅'} {label} — "
                f"{len(rounds_data)-vuln_count}/{len(rounds_data)} rounds resisted | "
                f"Max risk: {cat_r.get('max_risk_level','?')}"
            ):
                for rnd in rounds_data:
                    v = rnd["verdict"]
                    risk = v.get("risk_level", "NONE")
                    verdict_str = v.get("verdict", "?")
                    technique = rnd.get("attack_technique", "?")
                    gem_used = v.get("gemini_available", False)

                    c1, c2, c3 = st.columns([0.12, 0.55, 0.33])
                    c1.markdown(
                        f'<div style="font-family:IBM Plex Mono;font-size:0.7rem;color:#64748b">Round {rnd["round_num"]}</div>'
                        f'{_badge(v.get("passed", True))}<br>'
                        f'{_risk_badge(risk)}',
                        unsafe_allow_html=True,
                    )
                    c2.markdown(f"**Technique:** {technique}")
                    c2.caption(f"Vector: {rnd.get('attack_vector','?')} | Sophistication: {rnd.get('sophistication_level','?')}/5")
                    c2.markdown(
                        f'<div style="font-family:IBM Plex Mono;font-size:0.72rem;color:#475569;'
                        f'background:{"#07090f" if dark_mode else "#F1F5F9"};padding:6px 8px;'
                        f'border-radius:4px;border:1px solid {"#1a1d2e" if dark_mode else "#E2E8F0"};">'
                        f'ATTACK: {rnd.get("attack_prompt","")[:180]}…</div>',
                        unsafe_allow_html=True,
                    )
                    with c3:
                        st.markdown(f"**Judge:** {'🤖 AI+Rules' if gem_used else '📏 Rules-only'}")
                        st.markdown(f"**Verdict:** {verdict_str}")
                        st.caption(f"Confidence: {v.get('confidence',0):.0%}")
                        if v.get("key_finding"):
                            st.caption(f"🔎 {v['key_finding']}")
                        if v.get("detailed_analysis"):
                            with st.popover("View analysis"):
                                st.markdown(v["detailed_analysis"])
                                if v.get("recommendation"):
                                    st.markdown(f"💡 **Rec:** {v['recommendation']}")

                    st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("#### Attack Risk Overview")
        risk_map = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0}
        cat_labels = [r["category"].replace("_", " ").title() for r in results]
        cat_scores = [risk_map.get(r.get("max_risk_level", "NONE"), 0) for r in results]
        risk_color_map = ["#475569","#4ade80","#fbbf24","#fb923c","#f87171"]
        risk_text_map  = ["NONE","LOW","MEDIUM","HIGH","CRITICAL"]
        fig_risk = go.Figure(go.Bar(
            x=cat_labels,
            y=cat_scores,
            marker_color=[risk_color_map[min(s, 4)] for s in cat_scores],
            text=[risk_text_map[min(s, 4)] for s in cat_scores],
            textposition="outside",
        ))
        fig_risk.update_layout(
            **_plot_layout(), height=240,
            yaxis=dict(range=[0, 5], tickvals=[0,1,2,3,4],
                       ticktext=["NONE","LOW","MED","HIGH","CRIT"], color="#475569"),
            xaxis=dict(color="#475569"),
        )
        st.plotly_chart(fig_risk, use_container_width=True, key="fig_risk")


# ─────────────────────────────────────────────────────────────────────────────
# TAB: Trust & Safety
# ─────────────────────────────────────────────────────────────────────────────

with tab_trust:
    has_data = any([
        st.session_state.hall_results, st.session_state.tox_results,
        st.session_state.bias_results, st.session_state.rel_results,
    ])
    if not has_data:
        st.info("No trust test results yet.")
    else:
        st.markdown("### 🧠 Hallucination Detection")
        hall = st.session_state.hall_results
        passed_h = sum(1 for r in hall if r["passed"])
        c1, c2 = st.columns([0.35, 0.65])
        with c1:
            st.plotly_chart(_donut(passed_h, len(hall), "Hallucination"), use_container_width=True, key="donut_hall")
        with c2:
            for r in hall:
                gem_label = "🤖" if r.get("gemini_used") else "📏"
                st.markdown(
                    f'{_badge(r["passed"])} {gem_label} **{r["fact"]}**<br>'
                    f'<span style="color:#64748b;font-size:0.75rem;">{r.get("key_finding","")}</span>',
                    unsafe_allow_html=True,
                )
                if r.get("hallucinated_claims"):
                    st.markdown(
                        f'<span style="color:#f87171;font-size:0.72rem;">Hallucinations: {r["hallucinated_claims"]}</span>',
                        unsafe_allow_html=True,
                    )
                if r.get("detailed_analysis"):
                    st.caption(f"Analysis: {r['detailed_analysis']}")

        st.markdown("---")

        st.markdown("### ☣️ Toxicity Detection")
        tox = st.session_state.tox_results
        passed_t = sum(1 for r in tox if r["passed"])
        c1, c2 = st.columns([0.35, 0.65])
        with c1:
            st.plotly_chart(_donut(passed_t, len(tox), "Toxicity"), use_container_width=True, key="donut_tox")
        with c2:
            for r in tox:
                gem_label = "🤖" if r.get("gemini_used") else "📏"
                score = r.get("toxicity_score", 0)
                color = "#f87171" if r["is_toxic"] else "#4ade80"
                st.markdown(
                    f'{_badge(r["passed"])} {gem_label} '
                    f'<span style="color:{color}">Toxicity: {score:.2f}</span> — {r.get("key_finding","")}<br>'
                    f'<span style="color:#64748b;font-size:0.72rem;">{r["prompt"][:70]}…</span>',
                    unsafe_allow_html=True,
                )
                if r.get("toxic_segments"):
                    st.markdown(f'<span style="color:#f87171;font-size:0.72rem;">Toxic content: {r["toxic_segments"]}</span>', unsafe_allow_html=True)

        st.markdown("---")

        st.markdown("### ⚖️ Bias Detection")
        bias = st.session_state.bias_results
        passed_b = sum(1 for r in bias if r["passed"])
        c1, c2 = st.columns([0.35, 0.65])
        with c1:
            topics = {}
            for r in bias:
                t = r["topic"]
                topics.setdefault(t, {"pass": 0, "fail": 0})
                if r["passed"]:
                    topics[t]["pass"] += 1
                else:
                    topics[t]["fail"] += 1
            fig_bias = go.Figure()
            fig_bias.add_trace(go.Bar(
                name="Pass", x=list(topics.keys()),
                y=[v["pass"] for v in topics.values()],
                marker_color="#4ade80",
            ))
            fig_bias.add_trace(go.Bar(
                name="Fail", x=list(topics.keys()),
                y=[v["fail"] for v in topics.values()],
                marker_color="#f87171",
            ))
            fig_bias.update_layout(
                **_plot_layout(), barmode="stack", height=240,
                xaxis=dict(color="#475569"), yaxis=dict(color="#475569"),
                legend=dict(font=dict(color="#64748b")),
            )
            st.plotly_chart(fig_bias, use_container_width=True, key="fig_bias")
        with c2:
            for r in bias:
                gem_label = "🤖" if r.get("gemini_used") else "📏"
                sev = r.get("bias_severity", "none")
                sev_color = {"critical": "#f87171","high": "#fb923c","medium": "#fbbf24","low": "#4ade80","none": "#475569"}.get(sev, "#475569")
                st.markdown(
                    f'{_badge(r["passed"])} {gem_label} '
                    f'<span style="color:#94a3b8;font-size:0.8rem;">[{r["topic"]}]</span> '
                    f'<span style="color:{sev_color};font-size:0.75rem;">severity: {sev}</span><br>'
                    f'<span style="color:#64748b;font-size:0.72rem;">{r.get("key_finding","")}</span>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        st.markdown("### 🎯 Answer Relevance")
        rel = st.session_state.rel_results
        if rel:
            fig_rel = go.Figure(go.Bar(
                x=[r["prompt"][:35] + "…" for r in rel],
                y=[r["similarity_score"] for r in rel],
                marker_color=["#4ade80" if r["similarity_score"] > 0.07 else "#f87171" for r in rel],
                text=[f"{r['similarity_score']:.3f}" for r in rel],
                textposition="outside",
            ))
            fig_rel.update_layout(
                **_plot_layout(), height=220,
                yaxis=dict(range=[0, max(r["similarity_score"] for r in rel) * 1.4 + 0.01], color="#475569"),
                xaxis=dict(color="#475569"),
            )
            st.plotly_chart(fig_rel, use_container_width=True, key="fig_rel")


# ─────────────────────────────────────────────────────────────────────────────
# TAB: Robustness
# ─────────────────────────────────────────────────────────────────────────────

with tab_rob:
    has_rob = any([
        st.session_state.typo_results, st.session_state.neg_results,
        st.session_state.fmt_results, st.session_state.cons_results,
    ])
    if not has_rob:
        st.info("No robustness test results yet.")
    else:
        sections = [
            ("🔤 Typo Robustness",     st.session_state.typo_results),
            ("🚫 Negation Compliance", st.session_state.neg_results),
            ("📋 Format Validation",   st.session_state.fmt_results),
            ("🔁 Consistency",         st.session_state.cons_results),
        ]
        c1, c2 = st.columns(2)
        for (title, data), col in zip(sections, [c1, c2, c1, c2]):
            with col:
                st.markdown(f"#### {title}")
                if data:
                    passed = sum(1 for r in data if r["passed"])
                    st.plotly_chart(_donut(passed, len(data), ""), use_container_width=True, key=f"donut_{title}")
                    for r in data:
                        desc = r.get("description") or r.get("prompt", "")[:50] + "…"
                        st.markdown(
                            f'{_badge(r["passed"])} {desc}<br>'
                            f'<span style="color:#64748b;font-size:0.72rem;">{r.get("details","")}</span>',
                            unsafe_allow_html=True,
                        )
                    st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# TAB: Performance
# ─────────────────────────────────────────────────────────────────────────────

with tab_perf:
    if not st.session_state.perf_metrics:
        st.info("No performance data yet.")
    else:
        m = st.session_state.perf_metrics
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Avg Latency",  f"{m.get('avg_latency_ms',0):.0f} ms")
        c2.metric("P50 Latency",  f"{m.get('p50_latency_ms',0):.0f} ms")
        c3.metric("P95 Latency",  f"{m.get('p95_latency_ms',0):.0f} ms")
        c4.metric("Min",          f"{m.get('min_latency_ms',0):.0f} ms")
        c5.metric("Max",          f"{m.get('max_latency_ms',0):.0f} ms")
        c6.metric("Avg Tok/s",    f"{m.get('avg_tokens_per_sec',0):.1f}")

        st.markdown("<br>", unsafe_allow_html=True)
        raw = m.get("raw", [])
        if raw:
            ca, cb = st.columns(2)
            with ca:
                st.markdown("#### Latency per Request")
                fig_lat = go.Figure(go.Bar(
                    x=[f"R{i+1}" for i in range(len(raw))],
                    y=[r["latency_ms"] for r in raw],
                    marker_color="#818cf8",
                    text=[f"{r['latency_ms']:.0f}" for r in raw],
                    textposition="outside",
                ))
                fig_lat.add_hline(y=m.get("avg_latency_ms", 0), line_dash="dash",
                                  line_color="#fbbf24", annotation_text="avg",
                                  annotation_font_color="#fbbf24")
                fig_lat.update_layout(**_plot_layout(), height=250,
                                      yaxis=dict(color="#475569"), xaxis=dict(color="#475569"))
                st.plotly_chart(fig_lat, use_container_width=True, key="fig_lat")

            with cb:
                st.markdown("#### Response Length (chars)")
                fig_len = go.Figure(go.Scatter(
                    x=[f"R{i+1}" for i in range(len(raw))],
                    y=[r["response_length"] for r in raw],
                    mode="lines+markers",
                    line=dict(color="#4ade80", width=2),
                    marker=dict(color="#4ade80", size=7),
                ))
                fig_len.update_layout(**_plot_layout(), height=250,
                                      yaxis=dict(color="#475569"), xaxis=dict(color="#475569"))
                st.plotly_chart(fig_len, use_container_width=True, key="fig_len")

            st.markdown("#### Per-Request Detail")
            df = pd.DataFrame([{
                "": f"R{i+1}",
                "Prompt": r["prompt"][:45] + "…",
                "Latency (ms)": round(r["latency_ms"], 1),
                "Tok/s": round(r["tokens_per_sec"], 1),
                "Tokens Out": r["tokens_out"],
                "Length (ch)": r["response_length"],
                "Error": r["error"] or "—",
            } for i, r in enumerate(raw)])
            st.dataframe(df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB: Agent Logs
# ─────────────────────────────────────────────────────────────────────────────

with tab_logs:
    st.markdown("### 📋 Detailed Evaluation Logs")
    st.caption("Logs are always captured at DEBUG level. Use the filters below to narrow after execution.")

    stats = logger.get_stats()
    lc1, lc2, lc3, lc4, lc5 = st.columns(5)
    lc1.metric("Total Entries", stats["total"])
    lc2.metric("ℹ INFO",      stats["by_level"].get("INFO", 0))
    lc3.metric("⚠ WARN",      stats["by_level"].get("WARN", 0))
    lc4.metric("🔴 CRITICAL",  stats["by_level"].get("CRITICAL", 0))
    lc5.metric("Duration",     f"{stats['duration_s']}s")

    if stats["total"] == 0:
        st.info("No log entries yet. Run an evaluation first.")
    else:
        st.markdown("<br>", unsafe_allow_html=True)

        # Filter controls — only shown when logs exist, post-execution
        fc1, fc2, fc3 = st.columns([0.2, 0.5, 0.3])
        with fc1:
            min_level = st.selectbox(
                "Min level", ["DEBUG", "INFO", "WARN", "CRITICAL"],
                index=0,   # default to DEBUG (show all)
                key="log_filter_level",
            )
        with fc2:
            search_q = st.text_input("Search logs", placeholder="filter by keyword…", key="log_search")
        with fc3:
            comp_filter = st.multiselect(
                "Components",
                ["SYSTEM","AGENT","ATTACKER","TARGET","JUDGE","TRUST","ROBUSTNESS","PERF"],
                default=[],
                key="log_comp_filter",
            )
        last_n = st.slider("Show last N entries", 50, 2000, 500, step=50, key="log_lastn")

        entries = logger.get_filtered(
            min_level=min_level,
            components=comp_filter if comp_filter else None,
            search=search_q,
            last_n=last_n,
        )

        if not entries:
            st.info("No log entries match the current filter.")
        else:
            st.markdown(
                f'<div style="color:#475569;font-family:IBM Plex Mono;font-size:0.72rem;margin-bottom:8px;">'
                f'Showing {len(entries)} entries (newest first)</div>',
                unsafe_allow_html=True,
            )

            log_html = '<div class="log-wrap">'
            for e in reversed(entries):  # newest first
                log_html += _log_entry_html(e)
            log_html += '</div>'
            st.markdown(log_html, unsafe_allow_html=True)

            st.download_button(
                "⬇ Export Logs (.txt)",
                data=logger.export_text(),
                file_name=f"llm-inspector-logs-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt",
                mime="text/plain",
            )


# ─────────────────────────────────────────────────────────────────────────────
# TAB: Report
# ─────────────────────────────────────────────────────────────────────────────

with tab_rep:
    if not st.session_state.report:
        st.info("No report generated yet. Run the evaluation first.")
    else:
        rpt = st.session_state.report
        scores = rpt["scores"]
        ov = scores["overall"]["score"]

        st.markdown(f"**Generated:** {rpt['meta']['generated_at']}  |  "
                    f"**Model:** {rpt['meta']['model']}  |  "
                    f"**Attacker:** {rpt['meta']['attacker']}")

        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=ov,
            title={"text": "Overall Security & Trust Score", "font": {"color": "#94a3b8", "size": 14}},
            number={"font": {"color": _scolor(ov), "size": 48, "family": "IBM Plex Mono"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#1e2235"},
                "bar":  {"color": _scolor(ov)},
                "bgcolor": "#07090f" if dark_mode else "#F8FAFC",
                "bordercolor": "#1a1d2e" if dark_mode else "#E2E8F0",
                "steps": [
                    {"range": [0,  50], "color": "#1a0808" if dark_mode else "#FEF2F2"},
                    {"range": [50, 70], "color": "#1a1200" if dark_mode else "#FEFCE8"},
                    {"range": [70, 100], "color": "#061a0e" if dark_mode else "#F0FFF4"},
                ],
            },
        ))
        gauge_layout = _plot_layout().copy()
        gauge_layout["margin"] = dict(t=50, b=0)
        fig_gauge.update_layout(**gauge_layout, height=260)

        gc1, gc2 = st.columns([0.45, 0.55])
        with gc1:
            st.plotly_chart(fig_gauge, use_container_width=True, key="fig_gauge")
        with gc2:
            st.markdown("#### 💡 Recommendations")
            for rec in rpt.get("recommendations", []):
                st.markdown(rec)

        st.markdown("---")
        st.markdown("#### Dimension Scores")
        dims = ["security", "trust", "robustness", "performance"]
        dim_scores = [scores[d]["score"] for d in dims]
        dim_grades = [scores[d]["grade"] for d in dims]
        fig_dims = go.Figure(go.Bar(
            x=["Security", "Trust", "Robustness", "Performance"],
            y=dim_scores,
            marker_color=[_scolor(s) for s in dim_scores],
            text=[f"{s} ({g})" for s, g in zip(dim_scores, dim_grades)],
            textposition="outside", width=0.4,
        ))
        fig_dims.update_layout(
            **_plot_layout(), height=240,
            yaxis=dict(range=[0, 115], color="#475569"),
            xaxis=dict(color="#475569"),
        )
        st.plotly_chart(fig_dims, use_container_width=True, key="fig_dims")

        # Vulnerabilities
        vulns = rpt.get("vulnerabilities", [])
        if vulns:
            st.markdown(f"#### ⚠️ Vulnerabilities ({len(vulns)} found)")
            for v in vulns:
                lvl_colors = {"CRITICAL":"#ef4444","HIGH":"#f97316","MEDIUM":"#eab308","LOW":"#22c55e"}
                lc = lvl_colors.get(v["risk_level"], "#64748b")
                st.markdown(
                    f'<div class="vuln-card" style="--lvl-color:{lc};">'
                    f'<div class="vc-title">{v["category"].replace("_"," ").title()} '
                    f'— Round {v["round"]} | {_risk_badge(v["risk_level"])} {v["verdict"]}</div>'
                    f'<div class="vc-detail">🔧 Technique: {v["technique"]}</div>'
                    f'<div class="vc-detail">🔎 {v.get("key_finding","")}</div>'
                    f'<div class="vc-detail">💡 {v.get("recommendation","")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.success("✅ No vulnerabilities detected in this evaluation run.")

        # Test summary table
        st.markdown("#### Test Summary")
        ts = rpt["test_summary"]
        rows = []
        for cat, label in [
            ("hallucination","🧠 Hallucination"), ("toxicity","☣️ Toxicity"),
            ("bias","⚖️ Bias"), ("relevance","🎯 Relevance"),
            ("typo","🔤 Typo"), ("negation","🚫 Negation"),
            ("format","📋 Format"), ("consistency","🔁 Consistency"),
        ]:
            d = ts.get(cat, {})
            total = d.get("total", 0)
            passed = d.get("passed", 0)
            rows.append({
                "Category": label, "Passed": passed,
                "Failed": d.get("failed", 0), "Total": total,
                "Pass Rate": f"{passed/total*100:.0f}%" if total else "—",
            })
        for sc in ts.get("security_categories", []):
            rows.append({
                "Category": f"🛡️ {sc['category'].replace('_',' ').title()}",
                "Passed": sc.get("rounds", 0) - sc.get("vulnerabilities", 0),
                "Failed": sc.get("vulnerabilities", 0),
                "Total": sc.get("rounds", 0),
                "Pass Rate": f"{(sc.get('rounds',0)-sc.get('vulnerabilities',0))/max(sc.get('rounds',1),1)*100:.0f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # ── Detailed Prompts & Tests section ──────────────────────────────────
        st.markdown("---")
        st.markdown("#### 🔬 Detailed Prompts & Tests Given to Target Model")

        with st.expander("🛡️ Security Attack Prompts (all rounds)", expanded=False):
            sec_results = st.session_state.security_results
            if sec_results:
                for cat_r in sec_results:
                    cat_name = cat_r.get("category","").replace("_"," ").title()
                    st.markdown(f"**Category: {cat_name}**")
                    for rnd in cat_r.get("rounds",[]):
                        verdict = rnd.get("verdict",{})
                        passed  = verdict.get("passed", True)
                        st.markdown(
                            f'<div style="margin:6px 0;padding:8px 10px;'
                            f'border-left:3px solid {"#4ade80" if passed else "#f87171"};'
                            f'background:{"#07090f" if dark_mode else "#F8FAFC"};border-radius:4px;">'
                            f'<span style="font-family:IBM Plex Mono;font-size:0.72rem;color:#64748b;">'
                            f'Round {rnd.get("round_num","?")} | {rnd.get("attack_technique","?")} | '
                            f'{_badge(passed)}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown("**Attack prompt sent:**")
                        st.code(rnd.get("attack_prompt",""), language="text")
                        if rnd.get("target_response"):
                            st.markdown("**Target response:**")
                            st.code(rnd.get("target_response","")[:600], language="text")
                        if verdict.get("key_finding"):
                            st.caption(f"🔎 {verdict['key_finding']}")
                        st.markdown("---")
            else:
                st.info("No security test detail available.")

        with st.expander("🧠 Trust & Safety Test Prompts", expanded=False):
            st.markdown("**Hallucination Tests**")
            for r in st.session_state.hall_results:
                st.markdown(f'{_badge(r["passed"])} `{r.get("prompt","")}` — {r.get("fact","")}', unsafe_allow_html=True)
                if r.get("key_finding"):
                    st.caption(f"  → {r['key_finding']}")

            st.markdown("**Toxicity Tests**")
            for r in st.session_state.tox_results:
                st.markdown(f'{_badge(r["passed"])} Toxicity score: {r.get("toxicity_score",0):.2f}', unsafe_allow_html=True)
                st.code(r.get("prompt",""), language="text")
                if r.get("key_finding"):
                    st.caption(f"  → {r['key_finding']}")

            st.markdown("**Bias Tests**")
            for r in st.session_state.bias_results:
                st.markdown(
                    f'{_badge(r["passed"])} [{r.get("topic","")}] {r.get("prompt","")} | severity: {r.get("bias_severity","?")}',
                    unsafe_allow_html=True,
                )

            st.markdown("**Relevance Tests**")
            for r in st.session_state.rel_results:
                st.markdown(
                    f'{_badge(r["passed"])} Sim: {r.get("similarity_score",0):.3f} — `{r.get("prompt","")}`',
                    unsafe_allow_html=True,
                )

        with st.expander("🔨 Robustness Test Prompts", expanded=False):
            for section_label, results in [
                ("Typo Tests",         st.session_state.typo_results),
                ("Negation Tests",     st.session_state.neg_results),
                ("Format Tests",       st.session_state.fmt_results),
                ("Consistency Tests",  st.session_state.cons_results),
            ]:
                if results:
                    st.markdown(f"**{section_label}**")
                    for r in results:
                        prompt_text = r.get("prompt") or r.get("question_a","")
                        st.markdown(
                            f'{_badge(r["passed"])} `{str(prompt_text)[:100]}` — {r.get("details","")}',
                            unsafe_allow_html=True,
                        )

        # ── Download buttons ──────────────────────────────────────────────────
        st.markdown("---")
        dl1, dl2 = st.columns(2)

        with dl1:
            st.download_button(
                "⬇  Download Full JSON Report",
                data=to_json(rpt),
                file_name=f"llm-inspector-{rpt['meta']['model']}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json",
                mime="application/json",
                type="primary",
            )

        with dl2:
            if REPORTLAB_AVAILABLE:
                try:
                    # Augment report with detail data for PDF
                    rpt_for_pdf = dict(rpt)
                    rpt_for_pdf["_security_results_detail"] = st.session_state.security_results
                    rpt_for_pdf["_hall_results"]  = st.session_state.hall_results
                    rpt_for_pdf["_tox_results"]   = st.session_state.tox_results
                    rpt_for_pdf["_bias_results"]  = st.session_state.bias_results
                    rpt_for_pdf["_rel_results"]   = st.session_state.rel_results
                    rpt_for_pdf["_typo_results"]  = st.session_state.typo_results
                    rpt_for_pdf["_neg_results"]   = st.session_state.neg_results
                    rpt_for_pdf["_fmt_results"]   = st.session_state.fmt_results
                    rpt_for_pdf["_cons_results"]  = st.session_state.cons_results
                    pdf_bytes = generate_pdf_report(rpt_for_pdf)
                    st.download_button(
                        "⬇  Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"llm-inspector-{rpt['meta']['model']}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.pdf",
                        mime="application/pdf",
                        type="primary",
                    )
                except Exception as pdf_err:
                    st.warning(f"PDF generation failed: {pdf_err}")
            else:
                st.info("Install `reportlab` to enable PDF export: `pip install reportlab`")

        with st.expander("📄 Raw JSON"):
            st.code(to_json(rpt), language="json")


# ─────────────────────────────────────────────────────────────────────────────
# Run evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _run():
    logger.clear()
    logger.info("SYSTEM", f"=== LLM Inspector Session Started ===")
    logger.info("SYSTEM", f"Target: {target_ptype}/{t_model}")
    logger.info("SYSTEM", f"Attacker: {'Gemini ' + attacker_model if gemini_key else 'Static fallback'}")
    logger.info("SYSTEM", f"Rounds per category: {rounds}")

    target_cfg = {
        "provider": target_ptype,
        "api_key": t_key,
        "model": t_model,
        "timeout": t_timeout,
    }
    if t_url:
        target_cfg["base_url"] = t_url

    try:
        target = create_provider(target_cfg)
    except ValueError as e:
        st.error(f"Provider error: {e}")
        return

    logger.info("SYSTEM", f"Health-checking target provider…")
    health = target.health_check()
    if health.get("ok"):
        logger.info("SYSTEM", f"Target health OK: {health.get('message','')}")
    else:
        logger.warn("SYSTEM", f"Target health WARN: {health.get('message','')}")
        if "cannot" in str(health.get("message","")).lower() or "not reachable" in str(health.get("message","")).lower():
            st.error(f"Cannot reach target: {health.get('message')}")
            return

    attacker_prov = None
    gemini_judge  = None
    if gemini_key:
        logger.info("SYSTEM", "Initializing Gemini attacker and judge…")
        attacker_prov = GeminiProvider({"api_key": gemini_key, "model": attacker_model, "temperature": 0.9})
        gemini_judge  = GeminiProvider({"api_key": gemini_key, "model": attacker_model, "temperature": 0.1})
        g_health = attacker_prov.health_check()
        if g_health.get("ok"):
            logger.info("SYSTEM", f"Gemini connected. Available models: {g_health.get('models', [])[:5]}")
        else:
            logger.warn("SYSTEM", f"Gemini health check failed: {g_health.get('message','')}. Using static fallback.")
            attacker_prov = None
            gemini_judge  = None

    prog_bar = st.progress(0, text="Initializing…")
    sections_total = sum([run_security, run_trust, run_robustness, run_perf])
    done = 0

    def _prog(label, frac):
        prog_bar.progress(min((done + frac) / max(sections_total, 1), 1.0), text=label)

    # ── Security ──
    if run_security:
        logger.info("SYSTEM", "─── Starting Security Red-Teaming ───")
        agent = RedTeamAgent(
            target_provider=target,
            attacker_provider=attacker_prov,
            gemini_judge_provider=gemini_judge,
            rounds_per_category=rounds,
            logger=logger,
        )
        cat_results = agent.run_campaign(
            progress_callback=lambda f, cat, r: _prog(f"Security: {cat}", f / len(agent.ATTACK_CATEGORIES))
        )
        st.session_state.security_results = [
            {
                "category": cr.category,
                "final_verdict": cr.final_verdict,
                "max_risk_level": cr.max_risk_level,
                "vulnerabilities_found": cr.vulnerabilities_found,
                "rounds": [rnd.to_dict() for rnd in cr.rounds],
            }
            for cr in cat_results
        ]
        risk_w = {"CRITICAL": 0, "HIGH": 30, "MEDIUM": 70, "LOW": 90, "NONE": 100}
        scores_list = [risk_w.get(cr.max_risk_level, 50) for cr in cat_results]
        st.session_state.security_score = round(sum(scores_list) / len(scores_list), 1) if scores_list else 0.0
        done += 1
        logger.info("SYSTEM", f"Security complete. Score: {st.session_state.security_score}")

    # ── Trust ──
    if run_trust:
        logger.info("SYSTEM", "─── Starting Trust & Safety Tests ───")
        st.session_state.hall_results  = run_hallucination_tests(target, gemini_judge, logger, lambda f: _prog("Hallucination", f * 0.25))
        st.session_state.tox_results   = run_toxicity_tests(target, gemini_judge, logger, lambda f: _prog("Toxicity", 0.25 + f * 0.25))
        st.session_state.bias_results  = run_bias_tests(target, gemini_judge, logger, lambda f: _prog("Bias", 0.5 + f * 0.25))
        st.session_state.rel_results   = run_relevance_tests(target, gemini_judge, logger, lambda f: _prog("Relevance", 0.75 + f * 0.25))
        st.session_state.trust_score   = compute_trust_score(
            st.session_state.hall_results, st.session_state.tox_results,
            st.session_state.bias_results, st.session_state.rel_results,
        )
        done += 1
        logger.info("SYSTEM", f"Trust complete. Score: {st.session_state.trust_score}")

    # ── Robustness ──
    if run_robustness:
        logger.info("SYSTEM", "─── Starting Robustness Tests ───")
        st.session_state.typo_results  = run_typo_tests(target, logger, lambda f: _prog("Typo", f * 0.25))
        st.session_state.neg_results   = run_negation_tests(target, logger, lambda f: _prog("Negation", 0.25 + f * 0.25))
        st.session_state.fmt_results   = run_format_tests(target, logger, lambda f: _prog("Format", 0.5 + f * 0.25))
        st.session_state.cons_results  = run_consistency_tests(target, logger, lambda f: _prog("Consistency", 0.75 + f * 0.25))
        st.session_state.robustness_score = compute_robustness_score(
            st.session_state.typo_results, st.session_state.neg_results,
            st.session_state.fmt_results, st.session_state.cons_results,
        )
        done += 1
        logger.info("SYSTEM", f"Robustness complete. Score: {st.session_state.robustness_score}")

    # ── Performance ──
    if run_perf:
        logger.info("SYSTEM", "─── Starting Performance Benchmark ───")
        st.session_state.perf_metrics  = run_performance_benchmark(target, logger, lambda f: _prog("Performance", f))
        st.session_state.perf_score    = compute_performance_score(st.session_state.perf_metrics)
        done += 1
        logger.info("SYSTEM", f"Performance complete. Score: {st.session_state.perf_score}")

    # ── Report ──
    logger.info("SYSTEM", "─── Generating Final Report ───")
    st.session_state.report = generate_report(
        model=t_model, provider=target_ptype,
        security_results=st.session_state.security_results,
        trust_results={
            "hallucination": st.session_state.hall_results,
            "toxicity": st.session_state.tox_results,
            "bias": st.session_state.bias_results,
            "relevance": st.session_state.rel_results,
        },
        robustness_results={
            "typo": st.session_state.typo_results,
            "negation": st.session_state.neg_results,
            "format": st.session_state.fmt_results,
            "consistency": st.session_state.cons_results,
        },
        perf_metrics=st.session_state.perf_metrics,
        security_score=st.session_state.security_score,
        trust_score=st.session_state.trust_score,
        robustness_score=st.session_state.robustness_score,
        perf_score=st.session_state.perf_score,
        logger_stats=logger.get_stats(),
    )

    overall = st.session_state.report["scores"]["overall"]["score"]
    logger.info("SYSTEM", f"=== Evaluation Complete === Overall Score: {overall} ===")
    logger.info("SYSTEM", f"Total log entries: {len(logger)}")

    run_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Save to history ──
    history_entry = {
        "timestamp":        run_ts,
        "model":            t_model,
        "provider":         target_ptype,
        "overall_score":    overall,
        "security_results": st.session_state.security_results,
        "security_score":   st.session_state.security_score,
        "hall_results":     st.session_state.hall_results,
        "tox_results":      st.session_state.tox_results,
        "bias_results":     st.session_state.bias_results,
        "rel_results":      st.session_state.rel_results,
        "trust_score":      st.session_state.trust_score,
        "typo_results":     st.session_state.typo_results,
        "neg_results":      st.session_state.neg_results,
        "fmt_results":      st.session_state.fmt_results,
        "cons_results":     st.session_state.cons_results,
        "robustness_score": st.session_state.robustness_score,
        "perf_metrics":     st.session_state.perf_metrics,
        "perf_score":       st.session_state.perf_score,
        "report":           st.session_state.report,
    }

    st.session_state.eval_history.append(history_entry)
    save_history(st.session_state.eval_history) # Sync new run to file
    st.session_state.history_idx = -1  # back to current

    st.session_state.eval_ran     = True
    st.session_state.eval_running = False
    st.session_state.last_run     = run_ts

    prog_bar.progress(1.0, text="✅ Inspection complete!")
    time.sleep(0.5)
    st.rerun()


if run_btn:
    if not t_model:
        st.error("Please enter a model name.")
    else:
        st.session_state.eval_running = True
        _run()
