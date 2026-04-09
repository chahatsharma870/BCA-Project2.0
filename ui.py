"""
modules/ui.py
-------------
All Streamlit UI concerns for NexusAI:
  - Global CSS injection
  - Chat bubble renderer
  - Sidebar (model picker, mode selector, session controls)
"""

from __future__ import annotations

import streamlit as st

from config import AppConfig
from database import Database
from llm import OllamaClient
from voice import VoiceEngine


# ══════════════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════════════

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Design tokens ─────────────────────────────── */
:root {
    --bg:        #090c12;
    --surface:   #0f1320;
    --surface2:  #161b2b;
    --border:    #1e2540;
    --border-hi: #2d3560;
    --accent:    #4f9cf9;
    --accent-lo: rgba(79,156,249,0.12);
    --green:     #34d399;
    --green-lo:  rgba(52,211,153,0.12);
    --purple:    #a78bfa;
    --purple-lo: rgba(167,139,250,0.12);
    --amber:     #fbbf24;
    --amber-lo:  rgba(251,191,36,0.12);
    --red:       #f87171;
    --text:      #c8d3f5;
    --muted:     #3d4a6b;
    --radius:    14px;
}

/* ── Base ─────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', system-ui, sans-serif;
}

/* ── Sidebar ──────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Hide Streamlit chrome ────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Typography ───────────────────────────────── */
h1, h2, h3 {
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: -0.5px;
}

/* ── Chat bubbles ─────────────────────────────── */
.nexus-bubble {
    padding: 0.85rem 1.1rem;
    border-radius: var(--radius);
    margin-bottom: 0.6rem;
    border: 1px solid var(--border);
    background: var(--surface2);
    line-height: 1.75;
    font-size: 0.9rem;
    position: relative;
}
.nexus-bubble::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    border-radius: var(--radius) 0 0 var(--radius);
}
.bubble-user   { border-color: var(--border-hi); }
.bubble-user::before   { background: var(--accent);  }
.bubble-bot::before    { background: var(--green);   }
.bubble-health::before { background: var(--purple);  }
.bubble-search::before { background: var(--amber);   }

.bubble-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    display: block;
    margin-bottom: 6px;
    opacity: 0.7;
}
.label-user   { color: var(--accent);  }
.label-bot    { color: var(--green);   }
.label-health { color: var(--purple);  }
.label-search { color: var(--amber);   }

/* ── Pill badges ──────────────────────────────── */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 99px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.pill-online { background: var(--green-lo);  color: var(--green);  border: 1px solid var(--green);  }
.pill-error  { background: rgba(248,113,113,.1); color: var(--red); border: 1px solid var(--red); }

/* ── Info card ───────────────────────────────── */
.nexus-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.85rem;
}

/* ── Section label ───────────────────────────── */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1rem 0 0.3rem;
}

/* ── Inputs ──────────────────────────────────── */
.stTextInput input,
.stTextArea textarea,
[data-testid="stChatInput"] textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus,
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-lo) !important;
    outline: none !important;
}

/* ── Buttons ─────────────────────────────────── */
.stButton > button {
    background: var(--surface2) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: 9px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover {
    background: var(--accent-lo) !important;
    border-color: var(--accent) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(79,156,249,0.15) !important;
}
.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    color: #000 !important;
    border-color: var(--accent) !important;
}
.stButton > button[kind="primary"]:hover {
    background: #6badfa !important;
}

/* ── Selectbox / radio ───────────────────────── */
.stSelectbox > div > div,
.stRadio > div { background: var(--surface2) !important; }

/* ── File uploader ───────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 1px dashed var(--border-hi) !important;
    border-radius: var(--radius) !important;
}

/* ── Scrollbar ───────────────────────────────── */
::-webkit-scrollbar       { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

/* ── Divider ─────────────────────────────────── */
hr { border-color: var(--border) !important; margin: 0.75rem 0 !important; }

/* ── Chat message background ─────────────────── */
[data-testid="stChatMessage"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 0.75rem 1rem !important;
    margin-bottom: 0.5rem !important;
}
</style>
"""


def apply_global_styles() -> None:
    """Inject the global CSS into the Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def render_sidebar(
    llm: OllamaClient,
    db: Database,
    voice: VoiceEngine,
) -> tuple[str, str]:
    """Render the left sidebar and return selected model and application mode."""
    st.sidebar.title("NexusAI")
    st.sidebar.markdown("Local AI assistant with chat, PDF Q&A, search, voice, and health modes.")

    online = llm.is_running()
    status_label = "ONLINE" if online else "OFFLINE"
    status_class = "pill-online" if online else "pill-error"
    st.sidebar.markdown(
        f'<div class="pill {status_class}">{status_label}</div>',
        unsafe_allow_html=True,
    )

    models = llm.available_models()
    if not models:
        models = ["phi3"]

    if "selected_model" not in st.session_state or st.session_state.selected_model not in models:
        st.session_state.selected_model = models[0]

    model = st.sidebar.selectbox(
        "Model",
        models,
        index=models.index(st.session_state.selected_model) if st.session_state.selected_model in models else 0,
        key="sidebar_model",
    )
    st.session_state.selected_model = model

    mode = st.sidebar.radio(
        "Mode",
        [
            "💬  Chat",
            "🏥  Health Assistant",
            "📄  PDF Chat",
            "🔍  Web Search",
            "🎙️  Voice Chat",
        ],
        index=0,
        key="sidebar_mode",
    )

    st.sidebar.divider()
    st.session_state.streaming = st.sidebar.checkbox(
        "Streaming output",
        value=st.session_state.get("streaming", True),
        key="sidebar_streaming",
    )
    st.session_state.tts_enabled = st.sidebar.checkbox(
        "Enable text-to-speech",
        value=st.session_state.get("tts_enabled", True),
        key="sidebar_tts",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Session controls")

    if st.sidebar.button("Start new session", key="new_session"):
        st.session_state.session_id = Database.new_session_id()
        st.session_state.pdf_chunks = []
        st.session_state.pdf_name = None
        st.experimental_rerun()

    if st.sidebar.button("Clear current history", key="clear_history"):
        db.delete(st.session_state.session_id)
        st.success("Current session history cleared.")
        st.experimental_rerun()

    return model, mode


# ══════════════════════════════════════════════════════════════════════
#  Bubble renderer
# ══════════════════════════════════════════════════════════════════════

_BUBBLE_STYLES = {
    "user":   ("bubble-user",   "label-user",   "▶ you"),
    "health": ("bubble-health", "label-health", "◈ health-ai"),
    "search": ("bubble-search", "label-search", "◈ web-search"),
}
_DEFAULT_BOT = ("bubble-bot", "label-bot", "◈ nexus-ai")


def render_bubble(role: str, content: str, mode: str = "chat") -> None:
    """
    Render a single chat message as a styled HTML bubble.

    Args:
        role:    "user" or "assistant".
        content: Message text (supports Markdown via st.markdown).
        mode:    "chat" | "health" | "search" — controls accent colour.
    """
    if role == "user":
        bubble_cls, label_cls, label_text = _BUBBLE_STYLES["user"]
    else:
        bubble_cls, label_cls, label_text = _BUBBLE_STYLES.get(mode, _DEFAULT_BOT)

    # Render label with HTML, then content with Markdown support
    st.markdown(
        f'<div class="nexus-bubble {bubble_cls}">'
        f'<span class="bubble-label {label_cls}">{label_text}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    # We render content separately so st.markdown handles code blocks etc.
    st.markdown(content)


# ══════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════

def render_sidebar(
    llm: OllamaClient,
    db: Database,
    voice: VoiceEngine,
) -> tuple[str, str]:
    """
    Render the full sidebar and return (selected_model, selected_mode).
    """
    with st.sidebar:
        # ── Branding ─────────────────────────────────────────────
        st.markdown(
            """
            <div style="padding: 0.4rem 0 1.1rem 0">
              <div style="font-family:'JetBrains Mono',monospace;
                          font-size:1.4rem;color:#4f9cf9;letter-spacing:-1px">
                ⚡ NexusAI
              </div>
              <div style="font-size:0.62rem;color:#3d4a6b;
                          letter-spacing:3px;text-transform:uppercase">
                local · private · free
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Ollama status ─────────────────────────────────────────
        ollama_ok = llm.is_running()
        if ollama_ok:
            st.markdown('<span class="pill pill-online">● OLLAMA ONLINE</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="pill pill-error">● OLLAMA OFFLINE</span>', unsafe_allow_html=True)
            st.error(
                "Run `ollama serve` in a terminal, then pull a model:\n"
                "```\nollama pull phi3\n```",
                icon="⚠️",
            )

        st.divider()

        # ── Model ─────────────────────────────────────────────────
        st.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
        model = st.selectbox(
            "Model",
            llm.available_models(),
            label_visibility="collapsed",
        )

        # ── Streaming toggle ──────────────────────────────────────
        st.session_state.streaming = st.toggle(
            "⚡ Stream responses", value=st.session_state.get("streaming", True)
        )

        st.divider()

        # ── Mode ──────────────────────────────────────────────────
        st.markdown('<div class="section-label">Mode</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Mode",
            [
                "💬  Chat",
                "🏥  Health Assistant",
                "📄  PDF Chat",
                "🔍  Web Search",
                "🎙️  Voice Chat",
            ],
            label_visibility="collapsed",
        )

        st.divider()

        # ── TTS ───────────────────────────────────────────────────
        st.markdown('<div class="section-label">Voice Output (TTS)</div>', unsafe_allow_html=True)
        st.session_state.tts_enabled = st.toggle(
            "🔊 Speak replies aloud",
            value=st.session_state.get("tts_enabled", True),
        )

        st.divider()

        # ── Session controls ──────────────────────────────────────
        st.markdown('<div class="section-label">Session</div>', unsafe_allow_html=True)
        session_id = st.session_state.get("session_id")
        if session_id is None:
            session_id = Database.new_session_id()
            st.session_state.session_id = session_id

        st.markdown(
            f"<div style='font-family:monospace;font-size:0.65rem;color:#3d4a6b;"
            f"word-break:break-all'>{session_id}</div>",
            unsafe_allow_html=True,
        )

        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("🆕 New", use_container_width=True):
                st.session_state.session_id = Database.new_session_id()
                st.session_state.pdf_chunks = []
                st.session_state.pdf_name = None
                st.rerun()
        with col_clear:
            if st.button("🗑️ Clear", use_container_width=True):
                db.delete(st.session_state.session_id)
                st.rerun()

        # ── Past sessions ─────────────────────────────────────────
        sessions = db.sessions()
        if sessions:
            st.markdown(
                '<div class="section-label" style="margin-top:0.5rem">Past Sessions</div>',
                unsafe_allow_html=True,
            )
            chosen = st.selectbox(
                "Past",
                ["— select —"] + sessions,
                label_visibility="collapsed",
            )
            if chosen != "— select —" and chosen != st.session_state.session_id:
                st.session_state.session_id = chosen
                st.rerun()

        st.divider()

        # ── Stack info ────────────────────────────────────────────
        st.markdown(
            """
            <div style="font-size:0.7rem;color:#3d4a6b;line-height:1.9">
              <b style="color:#5a6899">Stack</b><br>
              Streamlit · Ollama · SQLite<br>
              PyPDF2 · faster-whisper<br>
              edge-tts · DuckDuckGo<br><br>
              <b style="color:#34d399">100% FREE · 100% LOCAL</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return model, mode
