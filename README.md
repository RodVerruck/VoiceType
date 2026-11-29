# VoiceType 🎙️

> **100% Offline, Lightweight Windows Voice-to-Text powered by C++ (`whisper.cpp`) — No GPU required, no cloud, no subscription.**

[🇧🇷 Leia em Português](README.pt-BR.md)

<!-- Tip: Record a 10-second GIF showing Alt+Q -> speak -> auto-paste and place it here! -->
<!-- ![VoiceType Demo](demo.gif) -->

## Why VoiceType?

- **100% Private & Offline:** Audio never leaves your computer. Ideal for corporate environments, sensitive notes, coding, and writing.
- **No GPU Needed:** Runs directly on CPU using the C++ `whisper.cpp` engine (`pywhispercpp`) with quantized `Q8_0` / `Q5_0` models (~450 MB RAM with `small-q8_0`).
- **Auto-Paste (`Ctrl+V`):** Press **`Alt + Q`** (or click the floating mic button), speak, press again, and the text is automatically pasted right where your cursor is — without stealing window focus.
- **Audio Feedback:** Crisp audio cues when recording starts and when transcription finishes.
- **Custom Vocabulary & Auto-Correction:** Configure `initial_prompt` and `replacements` in `config.json` to nail technical terms and mixed-language speech.

---

## Quick Start

### Option 1: Ready-to-use Windows `.exe` (Recommended)
1. Download the latest `VoiceType-Windows.zip` from the **Releases** page.
2. Place a Whisper GGML model (e.g. `ggml-small-q8_0.bin` or `ggml-large-v3-turbo-q5_0.bin`) inside the `models/` folder.
3. Run `VoiceType.exe`.

### Option 2: Run from Source (Python 3.10+)
```powershell
git clone https://github.com/RodVerruck/VoiceType.git
cd VoiceType
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### Usage
- **Global Hotkey:** Press **`Alt + Q`** from any application to start/stop recording.
- **Floating Button:** Click to record/stop, drag anywhere on screen (position is remembered), right-click for quick menu.
- **System Tray Icon:** Toggle Auto-Paste, sound alerts, floating button visibility, or switch Whisper models (`base`, `small`, `large-v3-turbo`).

---

## Supported Models (`models/` folder)

| Model File | Disk Size | Approx. RAM | Speed (CPU) | Best For |
|---|---:|---:|---|---|
| `ggml-base-q8_0.bin` | ~78 MB | ~250 MB | Ultra fast (~1s) | Older PCs / quick notes |
| `ggml-small-q8_0.bin` | ~252 MB | ~450 MB | Fast (~2–3s) | Daily use (best balance) |
| `ggml-large-v3-turbo-q5_0.bin` | ~574 MB | ~900 MB | Moderate (~4–7s) | Maximum accuracy & mixed languages |

*(Models can be downloaded from [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp/tree/main) or converted locally from OpenAI `.pt` checkpoints using `convert_pt_to_ggml.py`.)*

---

## Support This Project ☕

VoiceType is free and open source under the **MIT License**. If it saves you time every day, consider supporting its development:

- **Ko-fi (USD / International):** [https://ko-fi.com/rodrigoverruck](https://ko-fi.com/rodrigoverruck)
- **LivePix (Pix / Brazil):** [https://livepix.gg/rodverruck](https://livepix.gg/rodverruck)

Every contribution helps keep the project updated with new features!
