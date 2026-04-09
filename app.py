"""
NexusAI — Production-ready Local AI Chatbot
Entry point: run with `streamlit run app.py`
"""

import streamlit as st

# Page config MUST be the first Streamlit call
st.set_page_config(
    page_title="NexusAI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Internal modules
from config import AppConfig
from database import Database
from ui import apply_global_styles, render_sidebar, render_bubble
from llm import OllamaClient
from voice import VoiceEngine
from search import WebSearch
from pdf_utils import PDFProcessor


# ──────────────────────────────────────────────
#  Bootstrap session state with safe defaults
# ──────────────────────────────────────────────
def _init_session() -> None:
    """Initialise all session-state keys exactly once."""
    defaults = {
        "session_id": Database.new_session_id(),
        "pdf_chunks": [],
        "pdf_name": None,
        "tts_enabled": True,
        "streaming": True,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ──────────────────────────────────────────────
#  Mode handlers
# ──────────────────────────────────────────────
def handle_chat(db: Database, llm: OllamaClient, voice: VoiceEngine, model: str) -> None:
    """Standard multi-turn chat mode."""
    st.markdown("## 💬 Chat")
    st.caption("Full conversation memory · Persistent SQLite storage")
    st.divider()

    history = db.load(st.session_state.session_id, "chat")
    for role, content in history:
        render_bubble(role, content, mode="chat")

    col_inp, col_send = st.columns([6, 1])
    with col_inp:
        user_input = st.chat_input("Type a message…", key="chat_inp")

    if user_input and user_input.strip():
        text = user_input.strip()
        db.save(st.session_state.session_id, "chat", "user", text)
        render_bubble("user", text, mode="chat")

        with st.chat_message("assistant"):
            messages = db.to_messages(st.session_state.session_id, "chat")
            system = AppConfig.CHAT_SYSTEM_PROMPT

            if st.session_state.streaming:
                reply = llm.stream_chat(model, messages, system)
            else:
                with st.spinner("Thinking…"):
                    reply = llm.chat(model, messages, system)
                st.markdown(reply)

        db.save(st.session_state.session_id, "chat", "assistant", reply)
        voice.speak(reply)


def handle_health(db: Database, llm: OllamaClient, voice: VoiceEngine, model: str) -> None:
    """Structured health-information assistant."""
    st.markdown("## 🏥 Health Assistant")
    st.warning(
        "⚠️ **Disclaimer** — General health information only. "
        "**Not** a substitute for professional medical advice. "
        "Always consult a qualified healthcare professional.",
        icon="🩺",
    )

    history = db.load(st.session_state.session_id, "health")
    for role, content in history:
        render_bubble(role, content, mode="health")

    # Quick-symptom shortcuts
    st.caption("QUICK SYMPTOMS")
    quick_syms = ["Headache", "Fever", "Chest pain", "Cough", "Nausea", "Back pain", "Fatigue", "Sore throat"]
    cols = st.columns(len(quick_syms))
    quick_clicked = None
    for col, sym in zip(cols, quick_syms):
        if col.button(sym, use_container_width=True, key=f"qs_{sym}"):
            quick_clicked = sym

    symptom_input = st.text_area(
        "Describe your symptoms",
        height=100,
        placeholder=(
            "e.g. 'I have a throbbing headache on the right side for 2 hours, "
            "with light sensitivity and mild nausea…'"
        ),
        value=quick_clicked or "",
        key="health_inp",
    )

    if st.button("🔬 Analyze Symptoms", type="primary") and symptom_input.strip():
        trigger = symptom_input.strip()
        db.save(st.session_state.session_id, "health", "user", trigger)
        render_bubble("user", trigger, mode="health")

        with st.chat_message("assistant"):
            messages = db.to_messages(st.session_state.session_id, "health")
            if st.session_state.streaming:
                reply = llm.stream_chat(model, messages, AppConfig.HEALTH_SYSTEM_PROMPT)
            else:
                with st.spinner("Analyzing…"):
                    reply = llm.chat(model, messages, AppConfig.HEALTH_SYSTEM_PROMPT)
                st.markdown(reply)

        db.save(st.session_state.session_id, "health", "assistant", reply)
        voice.speak(reply)


def handle_pdf(db: Database, llm: OllamaClient, voice: VoiceEngine, model: str) -> None:
    """PDF ingestion and Q&A."""
    st.markdown("## 📄 PDF Chat")
    st.caption("Upload any PDF · Ask questions about its content")
    st.divider()

    uploaded = st.file_uploader("Upload a PDF", type="pdf", label_visibility="collapsed")

    if uploaded and uploaded.name != st.session_state.pdf_name:
        with st.spinner(f"Reading {uploaded.name}…"):
            raw = PDFProcessor.extract_text(uploaded)
        if raw.strip():
            st.session_state.pdf_chunks = PDFProcessor.chunk(raw, AppConfig.PDF_CHUNK_SIZE)
            st.session_state.pdf_name = uploaded.name
            st.success(
                f"✅ **{uploaded.name}** loaded — "
                f"{len(st.session_state.pdf_chunks)} chunks, {len(raw):,} characters"
            )
        else:
            st.error("❌ No readable text. Try a text-based PDF, not a scanned image.")

    if not st.session_state.pdf_name:
        st.info("📤 Upload a PDF above to get started.", icon="📄")
        return

    st.success(
        f"📄 Active: **{st.session_state.pdf_name}** "
        f"({len(st.session_state.pdf_chunks)} chunks)"
    )

    history = db.load(st.session_state.session_id, "pdf")
    for role, content in history:
        render_bubble(role, content, mode="chat")

    question = st.chat_input("Ask something about the document…", key="pdf_q")
    if question and question.strip():
        q = question.strip()
        db.save(st.session_state.session_id, "pdf", "user", q)
        render_bubble("user", q, mode="chat")

        chunk = PDFProcessor.best_chunk(st.session_state.pdf_chunks, q)
        msgs = [
            {
                "role": "user",
                "content": f"Document excerpt:\n'''\n{chunk}\n'''\n\nQuestion: {q}",
            }
        ]

        with st.chat_message("assistant"):
            if st.session_state.streaming:
                reply = llm.stream_chat(model, msgs, AppConfig.PDF_SYSTEM_PROMPT)
            else:
                with st.spinner("Searching document…"):
                    reply = llm.chat(model, msgs, AppConfig.PDF_SYSTEM_PROMPT)
                st.markdown(reply)

        db.save(st.session_state.session_id, "pdf", "assistant", reply)
        voice.speak(reply)


def handle_search(db: Database, llm: OllamaClient, voice: VoiceEngine, model: str) -> None:
    """DuckDuckGo search + AI summarization."""
    st.markdown("## 🔍 Web Search")
    st.caption("DuckDuckGo · AI-summarized · No API key required")
    st.divider()

    query = st.chat_input("Search anything…", key="search_q")

    history = db.load(st.session_state.session_id, "search")
    for role, content in history:
        render_bubble(role, content, mode="search")

    if query and query.strip():
        q = query.strip()
        db.save(st.session_state.session_id, "search", "user", q)
        render_bubble("user", q, mode="search")

        with st.spinner("Searching the web…"):
            raw_results = WebSearch.search(q)

        msgs = [
            {
                "role": "user",
                "content": (
                    f"Web search results for '{q}':\n\n{raw_results}\n\n"
                    "Provide a clear, structured, concise summary."
                ),
            }
        ]

        with st.chat_message("assistant"):
            if st.session_state.streaming:
                reply = llm.stream_chat(model, msgs, AppConfig.SEARCH_SYSTEM_PROMPT)
            else:
                with st.spinner("AI summarizing…"):
                    reply = llm.chat(model, msgs, AppConfig.SEARCH_SYSTEM_PROMPT)
                st.markdown(reply)

        full = f"**🔍 Query:** {q}\n\n{reply}\n\n---\n*Source: DuckDuckGo*"
        db.save(st.session_state.session_id, "search", "assistant", full)
        voice.speak(reply)


def handle_voice(db: Database, llm: OllamaClient, voice: VoiceEngine, model: str) -> None:
    """Browser-based voice chat (no PyAudio required)."""
    st.markdown("## 🎙️ Voice Chat")
    st.caption("Browser microphone · Whisper transcription · TTS playback")
    st.divider()

    st.info(
        "**How it works:** Record your voice using the button below. "
        "Your audio is transcribed locally with Whisper, then the AI responds "
        "both in text and voice.",
        icon="🎤",
    )

    history = db.load(st.session_state.session_id, "voice")
    for role, content in history:
        render_bubble(role, content, mode="chat")

    # Browser-based audio recorder (no PyAudio dependency)
    audio_bytes = voice.record_browser()

    if audio_bytes:
        with st.spinner("🔤 Transcribing with Whisper…"):
            transcript = voice.transcribe(audio_bytes)

        if transcript:
            st.success(f"**You said:** {transcript}")
            db.save(st.session_state.session_id, "voice", "user", transcript)
            render_bubble("user", transcript, mode="chat")

            messages = db.to_messages(st.session_state.session_id, "voice")
            with st.chat_message("assistant"):
                if st.session_state.streaming:
                    reply = llm.stream_chat(model, messages, AppConfig.VOICE_SYSTEM_PROMPT)
                else:
                    with st.spinner("Thinking…"):
                        reply = llm.chat(model, messages, AppConfig.VOICE_SYSTEM_PROMPT)
                    st.markdown(reply)

            db.save(st.session_state.session_id, "voice", "assistant", reply)
            voice.speak(reply)
        else:
            st.warning("Could not transcribe audio. Please try again or speak more clearly.")

    st.divider()
    st.caption("OR TYPE BELOW")
    fallback = st.chat_input("Type if mic unavailable…", key="voice_fallback")
    if fallback and fallback.strip():
        text = fallback.strip()
        db.save(st.session_state.session_id, "voice", "user", text)
        render_bubble("user", text, mode="chat")

        messages = db.to_messages(st.session_state.session_id, "voice")
        with st.chat_message("assistant"):
            if st.session_state.streaming:
                reply = llm.stream_chat(model, messages, AppConfig.VOICE_SYSTEM_PROMPT)
            else:
                with st.spinner("Thinking…"):
                    reply = llm.chat(model, messages, AppConfig.VOICE_SYSTEM_PROMPT)
                st.markdown(reply)

        db.save(st.session_state.session_id, "voice", "assistant", reply)
        voice.speak(reply)


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────
def main() -> None:
    _init_session()
    apply_global_styles()

    db = Database()
    llm = OllamaClient()
    voice = VoiceEngine()

    model, mode = render_sidebar(llm, db, voice)

    mode_map = {
        "💬  Chat": handle_chat,
        "🏥  Health Assistant": handle_health,
        "📄  PDF Chat": handle_pdf,
        "🔍  Web Search": handle_search,
        "🎙️  Voice Chat": handle_voice,
    }

    handler = mode_map.get(mode)
    if handler:
        handler(db, llm, voice, model)


if __name__ == "__main__":
    main()
