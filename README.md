# ⚡ NexusAI — Local AI Chatbot

> **100% local · 100% free · 100% private**  
> Powered by Ollama, Streamlit, and faster-whisper.

---

## 🗂️ Project Structure

```
nexusai/
├── app.py                  ← Entry point (run this)
├── requirements.txt
└── modules/
    ├── __init__.py
    ├── config.py           ← All constants & system prompts
    ├── database.py         ← SQLite chat history
    ├── llm.py              ← Ollama client (blocking + streaming)
    ├── voice.py            ← STT (Whisper) + TTS (edge-tts)
    ├── search.py           ← DuckDuckGo web search
    ├── pdf_utils.py        ← PDF extraction + retrieval
    └── ui.py               ← CSS, sidebar, bubble renderer
```

---

## 🚀 Setup & Run

### 1 — Install Ollama

Download from [ollama.com](https://ollama.com/) for your OS, then:

```bash
ollama serve                 # starts the local LLM server
ollama pull phi3             # download a model (~2 GB, fast)
# alternatives: ollama pull llama3 | mistral | gemma
```

### 2 — Create a Python 3.11 virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Linux users:** if `pyttsx3` fails, install espeak:
> ```bash
> sudo apt-get install espeak ffmpeg libespeak1
> ```

### 4 — Run the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## ✨ Features

| Mode | Description |
|---|---|
| 💬 **Chat** | Multi-turn conversation with full memory |
| 🏥 **Health Assistant** | Structured symptom analysis (not medical advice) |
| 📄 **PDF Chat** | Upload any PDF and ask questions |
| 🔍 **Web Search** | DuckDuckGo + AI summarisation |
| 🎙️ **Voice Chat** | Browser mic → Whisper STT → AI → edge-tts |

### Key Improvements Over Original

- **No PyAudio** — voice input uses browser MediaRecorder API
- **faster-whisper** — local Whisper STT, no external API key
- **edge-tts** — high-quality neural TTS via Microsoft (free)
- **Streaming responses** — tokens render live like ChatGPT
- **Modular codebase** — 7 focused modules, easy to extend
- **10% chunk overlap** — better PDF context at boundaries
- **Async TTS** — non-blocking audio playback
- **Proper connection management** — SQLite context manager
- **Indexed DB** — fast session lookups with SQL index
- **Python 3.11 compatible** — tested, no deprecated APIs

---

## ⚙️ Configuration

Edit `modules/config.py` to customise:

```python
AppConfig.WHISPER_MODEL    = "base"              # tiny/base/small/medium/large
AppConfig.EDGE_TTS_VOICE   = "en-US-AriaNeural"  # any edge-tts voice
AppConfig.PDF_CHUNK_SIZE   = 700                 # chars per PDF chunk
AppConfig.DB_HISTORY_LIMIT = 60                  # messages per session
```

---

## 📦 Dependencies Explained

| Package | Purpose | Replaces |
|---|---|---|
| `streamlit` | Web UI framework | — |
| `ollama` | Local LLM SDK | — |
| `faster-whisper` | Local speech-to-text | `SpeechRecognition` + Google |
| `audio-recorder-streamlit` | Browser mic widget | `PyAudio` (removed!) |
| `edge-tts` | Neural text-to-speech | — |
| `pyttsx3` | Offline TTS fallback | — |
| `PyPDF2` | PDF text extraction | — |
| `requests` | HTTP / DuckDuckGo | — |

---

## 🔧 Troubleshooting

**Ollama offline error** → run `ollama serve` in a terminal  
**Model not found** → run `ollama pull phi3`  
**Whisper slow first load** → model downloads once, cached after  
**edge-tts no audio** → check internet connection; pyttsx3 fallback activates  
**PDF no text** → use a text-based PDF, not a scanned image  
