"""
modules/voice.py
----------------
Voice I/O for NexusAI — NO PyAudio required.

Speech-to-Text  : faster-whisper (runs fully offline, CPU-friendly)
Browser Audio   : audio-recorder-streamlit (MediaRecorder API — no system deps)
Text-to-Speech  : edge-tts  (primary, Microsoft neural voices, async)
                  pyttsx3   (offline fallback, zero network)

All heavy imports are lazy to keep startup fast even when packages
are partially installed.
"""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
import threading
from typing import Optional

import streamlit as st

from config import AppConfig


# ── Optional dependency guards ─────────────────────────────────────────────

def _try_import(module_name: str):
    import importlib
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        return None


class VoiceEngine:
    """
    Manages speech-to-text transcription and text-to-speech playback.

    Design choices
    ──────────────
    • audio-recorder-streamlit  → browser MediaRecorder, works on all platforms
    • faster-whisper            → local Whisper inference, no OpenAI key needed
    • edge-tts                  → async neural TTS; falls back to pyttsx3 offline
    """

    def __init__(self) -> None:
        # Lazy-load heavy modules to keep startup fast
        self._whisper_model = None   # loaded on first use
        self._pyttsx3 = _try_import("pyttsx3")
        self._edge_tts = _try_import("edge_tts")
        self._faster_whisper = _try_import("faster_whisper")

    # ── Browser audio recording ────────────────────────────────────────────

    def record_browser(self) -> Optional[bytes]:
        """
        Render a browser-native audio recorder widget.

        Returns raw WAV/WebM bytes when the user finishes recording,
        or None while waiting.

        Uses `audio-recorder-streamlit` which leverages the browser's
        MediaRecorder API — no PyAudio, no system audio drivers needed.
        """
        try:
            from audio_recorder_streamlit import audio_recorder  # type: ignore
        except ModuleNotFoundError:
            st.error(
                "❌ `audio-recorder-streamlit` not installed.\n\n"
                "```bash\npip install audio-recorder-streamlit\n```"
            )
            return None

        st.markdown("#### 🎙️ Click to record:")
        audio_bytes: Optional[bytes] = audio_recorder(
            text="",
            recording_color="#ff4d6d",
            neutral_color="#00e5ff",
            icon_name="microphone",
            icon_size="2x",
            pause_threshold=3.0,    # seconds of silence before auto-stop
            sample_rate=16_000,     # 16 kHz — optimal for Whisper
        )
        return audio_bytes  # None until user records something

    # ── Speech-to-Text (Whisper) ───────────────────────────────────────────

    def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribe raw audio bytes using faster-whisper.

        Args:
            audio_bytes: Raw audio data (WAV / WebM / MP3).

        Returns:
            Transcribed string, or empty string on failure.
        """
        if self._faster_whisper is None:
            st.error(
                "❌ `faster-whisper` not installed.\n\n"
                "```bash\npip install faster-whisper\n```"
            )
            return ""

        # Lazy-load model on first transcription call
        if self._whisper_model is None:
            with st.spinner(f"Loading Whisper '{AppConfig.WHISPER_MODEL}' model…"):
                try:
                    WhisperModel = self._faster_whisper.WhisperModel  # type: ignore
                    self._whisper_model = WhisperModel(
                        AppConfig.WHISPER_MODEL,
                        device="cpu",
                        compute_type="int8",   # memory-efficient on CPU
                    )
                except Exception as exc:
                    st.error(f"Failed to load Whisper: {exc}")
                    return ""

        # Write bytes to a temp file (Whisper expects a file path)
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            segments, _ = self._whisper_model.transcribe(
                tmp_path,
                language=AppConfig.WHISPER_LANGUAGE,
                beam_size=5,
                vad_filter=True,        # skip silent sections
                vad_parameters={
                    "min_silence_duration_ms": 500,
                },
            )
            transcript = " ".join(s.text for s in segments).strip()
            return transcript

        except Exception as exc:
            st.warning(f"Transcription error: {exc}")
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # ── Text-to-Speech ────────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """
        Convert `text` to speech and play it inside Streamlit.

        Strategy (in priority order):
          1. edge-tts  → high-quality Microsoft neural voice, rendered via st.audio
          2. pyttsx3   → system TTS engine, runs in a background thread
          3. Silent    → if both unavailable
        """
        if not st.session_state.get("tts_enabled", True):
            return
        if not text or not text.strip():
            return

        truncated = text[: AppConfig.TTS_MAX_CHARS]
        # Strip markdown artifacts that sound bad when read aloud
        clean = self._strip_markdown(truncated)

        if self._edge_tts is not None:
            self._speak_edge(clean)
        elif self._pyttsx3 is not None:
            self._speak_pyttsx3(clean)
        # else: silently skip

    # ── Private TTS helpers ───────────────────────────────────────────────

    def _speak_edge(self, text: str) -> None:
        """Async edge-tts → audio bytes → st.audio playback."""
        try:
            audio_bytes = asyncio.run(self._edge_tts_bytes(text))
            if audio_bytes:
                st.audio(audio_bytes, format="audio/mp3", autoplay=True)
        except Exception as exc:
            # Gracefully fall through to pyttsx3 if available
            if self._pyttsx3 is not None:
                self._speak_pyttsx3(text)
            else:
                st.caption(f"⚠️ TTS unavailable: {exc}")

    async def _edge_tts_bytes(self, text: str) -> bytes:
        """Coroutine: generate MP3 bytes from edge-tts."""
        import edge_tts  # type: ignore

        communicate = edge_tts.Communicate(text, voice=AppConfig.EDGE_TTS_VOICE)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    def _speak_pyttsx3(self, text: str) -> None:
        """Offline pyttsx3 TTS in a daemon thread (non-blocking)."""
        def _run() -> None:
            try:
                engine = self._pyttsx3.init()  # type: ignore
                engine.setProperty("rate", AppConfig.TTS_RATE)
                engine.setProperty("volume", 0.9)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception:
                pass

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

    # ── Utilities ─────────────────────────────────────────────────────────

    @staticmethod
    def _strip_markdown(text: str) -> str:
        """Remove common Markdown syntax that sounds bad when read aloud."""
        import re
        text = re.sub(r"#{1,6}\s*", "", text)          # headings
        text = re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", text)  # bold/italic
        text = re.sub(r"`{1,3}.+?`{1,3}", "", text)    # code
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)     # images
        text = re.sub(r"\[(.+?)\]\(.*?\)", r"\1", text) # links
        text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullets
        text = re.sub(r"\n{2,}", " ", text)             # blank lines
        return text.strip()
