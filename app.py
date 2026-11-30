"""
VoiceType — Transcrição de voz local em segundo plano (faster-whisper CPU int8).

Recursos:
- Botão flutuante arrastável sempre visível no topo (clique para gravar/parar)
- Ícone na bandeja do sistema (System Tray) com menu de configurações
- Atalho global de teclado (padrão: Ctrl+Alt+Espaço)
- Cópia automática do texto transcrito para a área de transferência (Ctrl+V)
"""

import ctypes
import difflib
import io
import json
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
import wave
import webbrowser
import winsound

import numpy as np
import pyperclip
import pystray
import sounddevice as sd
from PIL import Image, ImageDraw
from pynput import keyboard
from pywhispercpp.model import Model as WhisperCppModel

if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(sys.executable)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Em builds --windowed (sem console), sys.stdout/stderr são None e bibliotecas C/Python falham ao chamar .flush()
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

USER_DATA_DIR = os.path.join(os.environ.get("APPDATA") or APP_DIR, "VoiceType") if getattr(sys, "frozen", False) else APP_DIR
CONFIG_PATH = os.path.join(USER_DATA_DIR, "config.json")
LEGACY_CONFIG_PATH = os.path.join(APP_DIR, "config.json")
MODELS_DIR = os.path.join(APP_DIR, "models")
SAMPLE_RATE = 16000

DEFAULT_CONFIG = {
    "model_size": "small",
    "ui_language": "en",
    "language": "auto",
    "initial_prompt": "",
    "replacements": {},
    "hotkey": "<alt>+q",
    "sound_feedback": True,
    "auto_paste": True,
    "paste_mode": "clipboard",
    "show_floating": True,
    "support_url": "https://ko-fi.com/rodrigoverruck",
    "pos_x": None,
    "pos_y": None,
    "device_index": None,
    "device_name": None,
}

I18N = {
    "en": {
        "record_toggle": "Record / Stop",
        "change_hotkey": "Change hotkey...",
        "learn_correction": "Learn correction...",
        "copy_last": "Copy last transcription",
        "show_floating": "Show floating button",
        "hide_floating": "Hide floating button",
        "auto_paste": "Auto-Paste",
        "insert_mode": "Insert mode",
        "mode_clipboard": "Clipboard (Ctrl+V — faster)",
        "mode_type": "Direct typing (best for terminals)",
        "sound_alerts": "Sound alerts",
        "speech_lang": "Speech language",
        "lang_auto": "Auto-detect",
        "ui_lang": "Interface language",
        "microphone": "Microphone",
        "mic_default": "Windows Default (auto)",
        "whisper_model": "Whisper model (C++)",
        "model_base": "base (fastest)",
        "model_small": "small (recommended)",
        "model_turbo": "large-v3-turbo (best accuracy)",
        "support": "Support this project",
        "quit": "Quit",
        "hotkey_title": "VoiceType — Change Hotkey",
        "hotkey_desc": "Choose a preset or press/type a custom hotkey:",
        "hotkey_presets": "Quick presets (terminal-friendly):",
        "hotkey_custom": "Custom (pynput format, e.g. <f9>, <pause>, <ctrl>+<alt>+r):",
        "hotkey_save": "Save & Apply",
        "hotkey_saved": "Hotkey active:",
        "hotkey_invalid": "Invalid hotkey format.",
        "learn_title": "VoiceType — Learn Correction",
        "learn_sec1": "1. Fix last transcription (edit what went wrong):",
        "learn_btn1": "Learn from sentence & Copy",
        "learn_no_recent": "No recent transcription to compare. Use the fields below.",
        "learn_learned_prefix": "Learned & copied: ",
        "learn_no_diff": "Copied! No changed words were detected.",
        "learn_sec2": "2. Or teach a word/phrase directly:",
        "learn_wrong_lbl": "When transcribed (wrong):",
        "learn_right_lbl": "Replace with (correct):",
        "learn_btn2": "Add correction",
        "learn_added": "Learned:",
        "learn_invalid": "Fill both fields with different words.",
        "learn_sec3": "Learned corrections:",
        "learn_remove": "Remove selected",
        "learn_removed": "Removed:",
    },
    "pt": {
        "record_toggle": "Gravar / Parar",
        "change_hotkey": "Alterar atalho...",
        "learn_correction": "Ensinar correção...",
        "copy_last": "Copiar última transcrição",
        "show_floating": "Mostrar botão flutuante",
        "hide_floating": "Ocultar botão flutuante",
        "auto_paste": "Colar automaticamente (Auto-Paste)",
        "insert_mode": "Modo de inserção",
        "mode_clipboard": "Clipboard (Ctrl+V — mais rápido)",
        "mode_type": "Digitar direto (ideal para terminais)",
        "sound_alerts": "Som de aviso",
        "speech_lang": "Idioma da fala",
        "lang_auto": "Detectar automaticamente",
        "ui_lang": "Idioma da interface",
        "microphone": "Microfone",
        "mic_default": "Padrão do Windows (automático)",
        "whisper_model": "Modelo Whisper (C++)",
        "model_base": "base (mais rápido)",
        "model_small": "small (recomendado)",
        "model_turbo": "large-v3-turbo (máxima precisão)",
        "support": "Apoiar o projeto",
        "quit": "Sair",
        "hotkey_title": "VoiceType — Alterar Atalho",
        "hotkey_desc": "Escolha um atalho rápido ou digite o seu:",
        "hotkey_presets": "Atalhos recomendados (não digitam no terminal):",
        "hotkey_custom": "Personalizado (ex.: <f9>, <pause>, <ctrl>+<alt>+r):",
        "hotkey_save": "Salvar e Aplicar",
        "hotkey_saved": "Atalho ativo:",
        "hotkey_invalid": "Formato de atalho inválido.",
        "learn_title": "VoiceType — Ensinar Correção",
        "learn_sec1": "1. Corrigir última transcrição (edite o que ficou errado):",
        "learn_btn1": "Aprender da frase e Copiar",
        "learn_no_recent": "Nenhuma transcrição recente para comparar. Use o campo abaixo.",
        "learn_learned_prefix": "Aprendido e copiado: ",
        "learn_no_diff": "Texto copiado! Nenhuma palavra alterada foi detectada.",
        "learn_sec2": "2. Ou ensine uma palavra/frase diretamente:",
        "learn_wrong_lbl": "Quando transcrever (errado):",
        "learn_right_lbl": "Corrigir para (certo):",
        "learn_btn2": "Adicionar correção",
        "learn_added": "Aprendido:",
        "learn_invalid": "Preencha os dois campos com palavras diferentes.",
        "learn_sec3": "Correções aprendidas:",
        "learn_remove": "Remover selecionada",
        "learn_removed": "Removido:",
    },
}

# Cores por estado
STATE_COLORS = {
    "loading": ("#334155", "#64748B"),      # Fundo, Borda
    "idle": ("#0F172A", "#38BDF8"),
    "recording": ("#991B1B", "#EF4444"),
    "transcribing": ("#78350F", "#F59E0B"),
    "copied": ("#065F46", "#10B981"),
    "error": ("#7F1D1D", "#F87171"),
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    source_path = CONFIG_PATH if os.path.exists(CONFIG_PATH) else LEGACY_CONFIG_PATH
    if os.path.exists(source_path):
        try:
            with open(source_path, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def save_config(cfg: dict) -> None:
    try:
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def create_tray_image(state: str = "idle", size: int = 64) -> Image.Image:
    """Desenha um ícone circular grande e nítido com microfone estilizado para a bandeja."""
    bg, ring = STATE_COLORS.get(state, STATE_COLORS["idle"])
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = 1
    draw.ellipse([pad, pad, size - pad - 1, size - pad - 1], fill=bg, outline=ring, width=5)

    # Desenho do microfone ampliado no centro
    cx, cy = size // 2, size // 2 - 2
    mic_w, mic_h = size * 0.28, size * 0.42
    # Cápsula
    draw.rounded_rectangle(
        [cx - mic_w / 2, cy - mic_h * 0.62, cx + mic_w / 2, cy + mic_h * 0.32],
        radius=mic_w / 2,
        fill="#FFFFFF",
    )
    # Arco suporte
    arc_r = mic_w * 0.88
    draw.arc(
        [cx - arc_r, cy - mic_h * 0.18, cx + arc_r, cy + mic_h * 0.62],
        start=0,
        end=180,
        fill="#FFFFFF",
        width=4,
    )
    # Haste e base
    draw.line([cx, cy + mic_h * 0.62, cx, cy + mic_h * 0.90], fill="#FFFFFF", width=4)
    draw.line(
        [cx - mic_w * 0.62, cy + mic_h * 0.90, cx + mic_w * 0.62, cy + mic_h * 0.90],
        fill="#FFFFFF",
        width=4,
    )
    return img


class VoiceTypeApp:
    def __init__(self):
        self.cfg = load_config()
        self.ui_queue: queue.Queue = queue.Queue()

        self.state = "loading"  # loading | idle | recording | transcribing | copied | error
        self.model = None
        self.model_backend = None  # "faster" | "openai"
        self.model_error: str | None = None
        self.model_lock = threading.Lock()

        self.recording = False
        self.audio_chunks: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None
        self.last_text = ""

        # UI Tkinter
        self.root = tk.Tk()
        self.root.title("VoiceType")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.transparent_key = "#010203"
        self.root.configure(bg=self.transparent_key)
        self.root.attributes("-transparentcolor", self.transparent_key)

        self.btn_size = 64
        self.canvas = tk.Canvas(
            self.root,
            width=self.btn_size,
            height=self.btn_size,
            bg=self.transparent_key,
            highlightthickness=0,
            cursor="hand2",
        )
        self.canvas.pack()

        self._position_window()
        self._draw_floating_button()

        # Eventos de mouse (clique vs arraste + menu de contexto)
        self._drag_start = (0, 0)
        self._win_start = (0, 0)
        self._moved = False
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_right_click)

        # Menu de contexto do botão flutuante
        self.popup_menu = tk.Menu(self.root, tearoff=0)
        self._build_popup_menu()

        self._apply_no_activate()

        if not self.cfg.get("show_floating", True):
            self.root.withdraw()

        self._pulse_phase = False
        self.kb_controller = keyboard.Controller()

        # Iniciar serviços em background
        self.tray_icon: pystray.Icon | None = None
        self.hotkey_listener: keyboard.GlobalHotKeys | None = None

        threading.Thread(target=self._load_model_worker, daemon=True).start()
        threading.Thread(target=self._run_tray, daemon=True).start()
        self._start_hotkey_listener()

        # Loop de atualização da UI
        self.root.after(50, self._process_ui_queue)
        self.root.after(450, self._pulse_tick)

    def t(self, key: str) -> str:
        lang = self.cfg.get("ui_language", "en")
        return I18N.get(lang, I18N["en"]).get(key, I18N["en"].get(key, key))

    def _hotkey_label(self) -> str:
        hk = self.cfg.get("hotkey", "<alt>+q")
        return hk.replace("<", "").replace(">", "").replace("+", " + ").title()

    def _build_popup_menu(self):
        self.popup_menu.delete(0, "end")
        self.popup_menu.add_command(label=f"{self.t('record_toggle')} ({self._hotkey_label()})", command=self.toggle_recording)
        self.popup_menu.add_command(label=self.t("change_hotkey"), command=self.open_hotkey_dialog)
        self.popup_menu.add_command(label=self.t("learn_correction"), command=self.open_learn_dialog)
        self.popup_menu.add_command(label=self.t("copy_last"), command=self.copy_last_text)
        self.popup_menu.add_separator()
        self.popup_menu.add_command(label=self.t("hide_floating"), command=self.hide_floating)
        self.popup_menu.add_command(label=self.t("quit"), command=self.quit_app)

    def _apply_no_activate(self):
        """Impede que clicar no botão flutuante roube o foco da janela onde o usuário está digitando."""
        try:
            self.root.update_idletasks()
            hwnd = ctypes.windll.user32.GetAncestor(self.root.winfo_id(), 2) or self.root.winfo_id()
            gwl_exstyle = -20
            ws_ex_noactivate = 0x08000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, gwl_exstyle)
            ctypes.windll.user32.SetWindowLongW(hwnd, gwl_exstyle, style | ws_ex_noactivate)
        except Exception:
            pass

    def _do_paste(self, text: str = ""):
        mode = self.cfg.get("paste_mode", "clipboard")
        if mode == "type" and text:
            def _type_worker():
                try:
                    for ch in text:
                        try:
                            self.kb_controller.type(ch)
                        except Exception:
                            pass
                        time.sleep(0.002)
                except Exception:
                    pass
            threading.Thread(target=_type_worker, daemon=True).start()
            return

        try:
            with self.kb_controller.pressed(keyboard.Key.ctrl):
                self.kb_controller.tap("v")
        except Exception:
            pass

    def _position_window(self):
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = self.cfg.get("pos_x")
        y = self.cfg.get("pos_y")
        if x is None or y is None:
            x = sw - self.btn_size - 32
            y = sh - self.btn_size - 90
        x = max(0, min(x, sw - self.btn_size))
        y = max(0, min(y, sh - self.btn_size))
        self.root.geometry(f"{self.btn_size}x{self.btn_size}+{x}+{y}")

    def _draw_floating_button(self):
        self.canvas.delete("all")
        s = self.btn_size
        bg, ring = STATE_COLORS.get(self.state, STATE_COLORS["idle"])

        if self.state == "recording" and self._pulse_phase:
            ring = "#FCA5A5"

        pad = 4
        self.canvas.create_oval(
            pad, pad, s - pad, s - pad,
            fill=bg, outline=ring, width=3,
        )

        cx, cy = s / 2, s / 2
        if self.state == "loading":
            self.canvas.create_text(cx, cy, text="...", fill="#E2E8F0", font=("Segoe UI", 14, "bold"))
        elif self.state == "transcribing":
            self.canvas.create_text(cx, cy, text="•••", fill="#FEF3C7", font=("Segoe UI", 13, "bold"))
        elif self.state == "copied":
            self.canvas.create_text(cx, cy, text="✓", fill="#FFFFFF", font=("Segoe UI", 20, "bold"))
        elif self.state == "recording":
            # Ícone de Stop (quadrado arredondado branco)
            r = 9
            self.canvas.create_rectangle(cx - r, cy - r, cx + r, cy + r, fill="#FFFFFF", outline="")
        else:
            # Ícone de Microfone
            self.canvas.create_oval(cx - 5, cy - 13, cx + 5, cy - 1, fill="#FFFFFF", outline="")
            self.canvas.create_rectangle(cx - 5, cy - 8, cx + 5, cy + 2, fill="#FFFFFF", outline="")
            self.canvas.create_oval(cx - 5, cy - 3, cx + 5, cy + 7, fill="#FFFFFF", outline="")
            self.canvas.create_arc(
                cx - 9, cy - 4, cx + 9, cy + 12,
                start=180, extent=180, style=tk.ARC, outline="#FFFFFF", width=2,
            )
            self.canvas.create_line(cx, cy + 12, cx, cy + 17, fill="#FFFFFF", width=2)
            self.canvas.create_line(cx - 6, cy + 17, cx + 6, cy + 17, fill="#FFFFFF", width=2)

    def _pulse_tick(self):
        if self.state == "recording":
            self._pulse_phase = not self._pulse_phase
            self._draw_floating_button()
        self.root.after(450, self._pulse_tick)

    def _set_state(self, new_state: str):
        self.state = new_state
        self._draw_floating_button()
        if self.tray_icon is not None:
            try:
                self.tray_icon.icon = create_tray_image(new_state)
            except Exception:
                pass

    def _build_wav_bytes(self, notes: list[tuple[float, float]], vol: float = 0.28) -> bytes:
        sr = 44100
        # 35ms de silêncio inicial evita que headsets USB/BT cortem o ataque do som
        parts = [np.zeros(int(sr * 0.035), dtype=np.float32)]
        for freq, dur in notes:
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            w = np.sin(2 * np.pi * freq * t) * vol
            fade = min(len(w) // 3, int(sr * 0.015))
            if fade > 0:
                env = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                w[:fade] *= env
                w[-fade:] *= env[::-1]
            parts.append(w)
        pcm = np.clip(np.concatenate(parts) * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    def _beep(self, kind: str):
        if not self.cfg.get("sound_feedback", True):
            return

        patterns = {
            "start": [(660, 0.075), (880, 0.11)],
            "stop": [(587, 0.09)],
            "done": [(784, 0.08), (1046.5, 0.14)],
            "error": [(330, 0.11), (262, 0.15)],
        }
        notes = patterns.get(kind)
        if not notes:
            return

        if not hasattr(self, "_wav_cache"):
            self._wav_cache = {}
        wav_data = self._wav_cache.get(kind)
        if wav_data is None:
            wav_data = self._build_wav_bytes(notes)
            self._wav_cache[kind] = wav_data

        def _play():
            try:
                winsound.PlaySound(wav_data, winsound.SND_MEMORY)
            except Exception:
                pass

        threading.Thread(target=_play, daemon=True).start()

    # --- Mouse no botão flutuante ---
    def _on_press(self, event):
        self._drag_start = (event.x_root, event.y_root)
        self._win_start = (self.root.winfo_x(), self.root.winfo_y())
        self._moved = False

    def _on_drag(self, event):
        dx = event.x_root - self._drag_start[0]
        dy = event.y_root - self._drag_start[1]
        if abs(dx) > 8 or abs(dy) > 8:
            self._moved = True
        if self._moved:
            nx = self._win_start[0] + dx
            ny = self._win_start[1] + dy
            self.root.geometry(f"+{nx}+{ny}")

    def _on_release(self, _event):
        if self._moved:
            self.cfg["pos_x"] = self.root.winfo_x()
            self.cfg["pos_y"] = self.root.winfo_y()
            save_config(self.cfg)
        else:
            self.toggle_recording()

    def _on_right_click(self, event):
        try:
            self.popup_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.popup_menu.grab_release()

    # --- Carregamento do modelo (Motor C++ whisper.cpp) ---
    def _load_model_worker(self, model_size: str | None = None):
        target = model_size or self.cfg.get("model_size", "small")
        self.model_error = None
        self.ui_queue.put(("state", "loading"))
        try:
            threads = min(8, max(4, (os.cpu_count() or 4) * 2 // 3))
            candidates = [
                (target, os.path.join(MODELS_DIR, f"ggml-{target}-q8_0.bin")),
                (target, os.path.join(MODELS_DIR, f"ggml-{target}-q5_0.bin")),
                (target, os.path.join(MODELS_DIR, f"ggml-{target}.bin")),
                ("small", os.path.join(MODELS_DIR, "ggml-small-q8_0.bin")),
                ("small", os.path.join(MODELS_DIR, "ggml-small.bin")),
            ]
            ggml_path = None
            for cand_name, cand_path in candidates:
                if os.path.exists(cand_path):
                    target = cand_name
                    ggml_path = cand_path
                    break
            if ggml_path is None:
                raise FileNotFoundError(f"Arquivo do modelo não encontrado em: {MODELS_DIR}")

            use_beam = "large" not in target.lower()
            loaded = WhisperCppModel(
                ggml_path,
                n_threads=threads,
                params_sampling_strategy=(1 if use_beam else 0),
                redirect_whispercpp_logs_to=os.devnull,
            )

            with self.model_lock:
                self.model = loaded
                self.model_backend = "whispercpp"
            self.cfg["model_size"] = target
            save_config(self.cfg)
            self.ui_queue.put(("state", "idle"))
        except Exception as e:
            self.model_error = (
                f"Não foi possível carregar o modelo '{target}'.\n\n"
                f"Detalhe: {e}"
            )
            self.ui_queue.put(("model_error", self.model_error))

    # --- Gravação e Transcrição ---
    def toggle_recording(self):
        if self.state == "loading":
            self._beep("error")
            return
        if self.model is None:
            self._beep("error")
            if self.model_error:
                messagebox.showerror("VoiceType — Modelo não carregado", self.model_error)
            return
        if self.state == "transcribing":
            return
        if not self.recording:
            self._start_recording()
        else:
            self._stop_and_transcribe()

    def _refresh_audio_devices(self):
        """Reinicializa o PortAudio para enxergar headsets conectados/desconectados em tempo real."""
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

    def _list_input_devices(self) -> list[tuple[int, str]]:
        """Lista os microfones de entrada do hostapi padrão do Windows (sem duplicatas)."""
        self._refresh_audio_devices()
        try:
            default_api = sd.default.hostapi
            devices = sd.query_devices()
        except Exception:
            return []

        seen: set[str] = set()
        result: list[tuple[int, str]] = []
        for idx, info in enumerate(devices):
            if info.get("max_input_channels", 0) <= 0:
                continue
            if default_api is not None and info.get("hostapi") != default_api:
                continue
            name = (info.get("name") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            result.append((idx, name))
        return result

    def _resolve_input_device(self):
        """Atualiza dispositivos e resolve o microfone escolhido pelo nome (ou padrão do Windows)."""
        self._refresh_audio_devices()
        target_name = (self.cfg.get("device_name") or "").strip()
        if target_name:
            try:
                default_api = sd.default.hostapi
                for idx, info in enumerate(sd.query_devices()):
                    if info.get("max_input_channels", 0) > 0 and (info.get("name") or "").strip() == target_name:
                        if default_api is None or info.get("hostapi") == default_api:
                            return idx
            except Exception:
                pass
            return None
        return self.cfg.get("device_index")

    def _start_recording(self):
        self.audio_chunks = []
        dev = self._resolve_input_device()

        def _callback(indata, _frames, _time_info, status):
            if status:
                pass
            if self.recording:
                self.audio_chunks.append(indata.copy())

        try:
            self.recording = True
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=dev,
                callback=_callback,
            )
            self.stream.start()
            self._set_state("recording")
            self._beep("start")
        except Exception as e:
            self.recording = False
            self._set_state("error")
            self._beep("error")
            self.ui_queue.put(("notify", f"Erro no microfone: {e}"))
            self.root.after(2000, lambda: self._set_state("idle"))

    def _stop_and_transcribe(self):
        self.recording = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

        self._beep("stop")

        if not self.audio_chunks:
            self._set_state("idle")
            return

        audio = np.concatenate(self.audio_chunks, axis=0).flatten()
        self.audio_chunks = []

        if len(audio) < int(SAMPLE_RATE * 0.25):
            self._set_state("idle")
            return

        self._set_state("transcribing")
        threading.Thread(target=self._transcribe_worker, args=(audio,), daemon=True).start()

    def _has_speech_energy(self, audio: np.ndarray) -> tuple[bool, float]:
        """Verifica se o áudio tem energia compatível com voz humana (evita alucinações em silêncio/zumbido)."""
        if len(audio) == 0:
            return False, 0.0
        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < 0.002:
            return False, rms

        if rms < 0.006 and len(audio) >= 512:
            freqs = np.fft.rfftfreq(len(audio), d=1.0 / SAMPLE_RATE)
            mag2 = np.abs(np.fft.rfft(audio)) ** 2
            total_energy = float(np.sum(mag2)) + 1e-12
            vocal_mask = (freqs >= 250.0) & (freqs <= 3500.0)
            vocal_ratio = float(np.sum(mag2[vocal_mask])) / total_energy
            if vocal_ratio < 0.25:
                return False, rms
        return True, rms

    def _filter_hallucinations(self, text: str, dur_sec: float, raw_rms: float) -> str:
        """Remove alucinações clássicas do Whisper em silêncio, ruído ou fim de legenda."""
        cleaned = re.sub(r"[\[\(]\s*(?:m[uú]sica|music|sil[eê]ncio|silence|inaud[ií]vel|applause|aplausos|risos|laughter)\s*[\]\)]", "", text, flags=re.IGNORECASE)
        cleaned = cleaned.replace("♪", "").strip()
        if not cleaned:
            return ""

        norm = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()
        if not norm:
            return ""

        always_hallucinations = {
            "legendas pela comunidade",
            "legendas pela comunidade amaraorg",
            "legendado por",
            "obrigado por assistir",
            "obrigada por assistir",
            "inscreva se no canal",
            "thanks for watching",
            "thank you for watching",
            "subtitles by",
            "amaraorg",
            "please subscribe",
        }
        if any(phrase in norm for phrase in always_hallucinations):
            return ""

        ambiguous_short = {"obrigado", "obrigada", "thank you", "thanks", "you", "bye"}
        if norm in ambiguous_short and (raw_rms < 0.008 or dur_sec < 0.6):
            return ""

        # Colapsa loops repetitivos do Whisper (ex: "não não não não não")
        cleaned = re.sub(r"\b(\w+)(?:\s+\1){4,}\b", r"\1", cleaned, flags=re.IGNORECASE).strip()
        return cleaned

    def _transcribe_worker(self, audio: np.ndarray):
        try:
            with self.model_lock:
                model = self.model
                backend = self.model_backend
            if model is None:
                self.ui_queue.put(("state", "idle"))
                return

            # Remove DC offset e recorta silêncio longo nas pontas
            audio = audio - float(np.mean(audio))
            peak = float(np.max(np.abs(audio)))
            if peak < 0.003:
                self.ui_queue.put(("transcribed", ""))
                return

            active = np.where(np.abs(audio) >= 0.005)[0]
            if len(active) > 0:
                pad = int(SAMPLE_RATE * 0.15)
                i0 = max(0, int(active[0]) - pad)
                i1 = min(len(audio), int(active[-1]) + pad)
                audio = audio[i0:i1]

            has_voice, raw_rms = self._has_speech_energy(audio)
            if not has_voice:
                self.ui_queue.put(("transcribed", ""))
                return

            dur_sec = len(audio) / SAMPLE_RATE

            # Normalização robusta (usa percentil 99 para que estalos de tecla não abafem a voz)
            speech_level = float(np.percentile(np.abs(audio), 99))
            if 0.003 < speech_level < 0.45:
                gain = min(15.0, 0.55 / speech_level)
                audio = np.clip(audio * gain, -1.0, 1.0)

            lang = (self.cfg.get("language") or "auto").strip()
            prompt = (self.cfg.get("initial_prompt") or "").strip()
            model_name = (self.cfg.get("model_size") or "").lower()
            is_large = "large" in model_name
            kwargs = {
                "language": "" if lang == "auto" else lang,
                "no_timestamps": True,
                "audio_ctx": 0,
                "temperature": 0.0,
                "no_context": True,
                "suppress_blank": True,
                "suppress_nst": True,
                "no_speech_thold": 0.6,
                "entropy_thold": 2.4,
            }
            if not is_large:
                kwargs["beam_search"] = {"beam_size": 4, "patience": -1.0}
            if prompt:
                kwargs["initial_prompt"] = prompt

            segments = model.transcribe(audio, **kwargs)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            text = self._filter_hallucinations(text, dur_sec, raw_rms)
            if text:
                text = self._apply_replacements(text)
            self.ui_queue.put(("transcribed", text))
        except Exception as e:
            self.ui_queue.put(("error", f"Erro na transcrição: {e}"))

    def _apply_replacements(self, text: str) -> str:
        replacements = self.cfg.get("replacements") or {}
        # Aplica primeiro termos mais longos (frases) antes de palavras avulsas
        for wrong, right in sorted(replacements.items(), key=lambda kv: len(kv[0]), reverse=True):
            if wrong:
                text = re.sub(rf"\b{re.escape(wrong)}\b", right, text, flags=re.IGNORECASE)
        return text

    def _learn_pair(self, wrong: str, right: str) -> bool:
        w = wrong.strip().strip(".,;:!?\"'()[]{}")
        r = right.strip().strip(".,;:!?\"'()[]{}")
        if not w or not r or w.lower() == r.lower():
            return False
        repl = self.cfg.setdefault("replacements", {})
        repl[w.lower()] = r
        # Reforça o termo correto no initial_prompt para ajudar o Whisper acusticamente
        prompt = (self.cfg.get("initial_prompt") or "").strip()
        if r.lower() not in prompt.lower() and len(prompt) < 420:
            self.cfg["initial_prompt"] = (f"{prompt}, {r}" if prompt else r)
        save_config(self.cfg)
        return True

    def open_learn_dialog(self):
        if getattr(self, "_learn_win", None) is not None:
            try:
                if self._learn_win.winfo_exists():
                    self._learn_win.lift()
                    self._learn_win.focus_force()
                    return
            except Exception:
                pass

        win = tk.Toplevel(self.root)
        self._learn_win = win
        win.title(self.t("learn_title"))
        win.configure(bg="#0F172A")
        win.attributes("-topmost", True)
        win.resizable(False, False)

        w, h = 500, 520
        sx = (win.winfo_screenwidth() - w) // 2
        sy = (win.winfo_screenheight() - h) // 2
        win.geometry(f"{w}x{h}+{sx}+{sy}")

        lbl_fg = "#E2E8F0"
        muted_fg = "#94A3B8"
        entry_bg = "#1E293B"

        pad_frame = tk.Frame(win, bg="#0F172A", padx=16, pady=14)
        pad_frame.pack(fill="both", expand=True)

        # Seção 1: Corrigir última transcrição
        tk.Label(
            pad_frame,
            text=self.t("learn_sec1"),
            bg="#0F172A", fg=lbl_fg, font=("Segoe UI", 10, "bold"), anchor="w",
        ).pack(fill="x")

        original_text = self.last_text or ""
        txt_box = tk.Text(
            pad_frame, height=4, bg=entry_bg, fg="#FFFFFF", insertbackground="#38BDF8",
            font=("Segoe UI", 10), relief="flat", wrap="word", padx=8, pady=6,
        )
        txt_box.pack(fill="x", pady=(6, 6))
        txt_box.insert("1.0", original_text)

        status_var = tk.StringVar(value="")

        def learn_from_sentence():
            edited = txt_box.get("1.0", "end").strip()
            if not original_text.strip():
                status_var.set(self.t("learn_no_recent"))
                return
            orig_words = original_text.split()
            edit_words = edited.split()
            sm = difflib.SequenceMatcher(None, [x.lower() for x in orig_words], [x.lower() for x in edit_words])
            learned = []
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "replace":
                    w_part = " ".join(orig_words[i1:i2])
                    r_part = " ".join(edit_words[j1:j2])
                    if self._learn_pair(w_part, r_part):
                        learned.append(f"'{w_part}' → '{r_part}'")
            if edited:
                self.last_text = edited
                pyperclip.copy(edited)
            refresh_list()
            if learned:
                status_var.set(self.t("learn_learned_prefix") + ", ".join(learned))
            else:
                status_var.set(self.t("learn_no_diff"))

        tk.Button(
            pad_frame, text=self.t("learn_btn1"), command=learn_from_sentence,
            bg="#0284C7", fg="#FFFFFF", activebackground="#0369A1", activeforeground="#FFFFFF",
            relief="flat", font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2",
        ).pack(anchor="e", pady=(0, 12))

        # Seção 2: Ensinar manualmente (De -> Para)
        tk.Label(
            pad_frame,
            text=self.t("learn_sec2"),
            bg="#0F172A", fg=lbl_fg, font=("Segoe UI", 10, "bold"), anchor="w",
        ).pack(fill="x")

        row = tk.Frame(pad_frame, bg="#0F172A")
        row.pack(fill="x", pady=(6, 6))

        left_col = tk.Frame(row, bg="#0F172A")
        left_col.pack(side="left", fill="x", expand=True, padx=(0, 6))
        tk.Label(left_col, text=self.t("learn_wrong_lbl"), bg="#0F172A", fg=muted_fg, font=("Segoe UI", 8)).pack(anchor="w")
        wrong_entry = tk.Entry(left_col, bg=entry_bg, fg="#FFFFFF", insertbackground="#38BDF8", relief="flat", font=("Segoe UI", 10))
        wrong_entry.pack(fill="x", ipady=4, pady=(2, 0))

        right_col = tk.Frame(row, bg="#0F172A")
        right_col.pack(side="left", fill="x", expand=True, padx=(6, 0))
        tk.Label(right_col, text=self.t("learn_right_lbl"), bg="#0F172A", fg=muted_fg, font=("Segoe UI", 8)).pack(anchor="w")
        right_entry = tk.Entry(right_col, bg=entry_bg, fg="#FFFFFF", insertbackground="#38BDF8", relief="flat", font=("Segoe UI", 10))
        right_entry.pack(fill="x", ipady=4, pady=(2, 0))

        def add_manual():
            w_txt = wrong_entry.get().strip()
            r_txt = right_entry.get().strip()
            if self._learn_pair(w_txt, r_txt):
                wrong_entry.delete(0, "end")
                right_entry.delete(0, "end")
                refresh_list()
                status_var.set(f"{self.t('learn_added')} '{w_txt}' → '{r_txt}'")
            else:
                status_var.set(self.t("learn_invalid"))

        tk.Button(
            pad_frame, text=self.t("learn_btn2"), command=add_manual,
            bg="#10B981", fg="#FFFFFF", activebackground="#059669", activeforeground="#FFFFFF",
            relief="flat", font=("Segoe UI", 9, "bold"), padx=12, pady=5, cursor="hand2",
        ).pack(anchor="e", pady=(2, 10))

        # Seção 3: Lista de correções salvas
        tk.Label(
            pad_frame, text=self.t("learn_sec3"),
            bg="#0F172A", fg=muted_fg, font=("Segoe UI", 9), anchor="w",
        ).pack(fill="x")

        listbox = tk.Listbox(
            pad_frame, height=6, bg=entry_bg, fg="#E2E8F0", selectbackground="#0284C7",
            relief="flat", font=("Segoe UI", 9),
        )
        listbox.pack(fill="both", expand=True, pady=(4, 6))

        def refresh_list():
            listbox.delete(0, "end")
            for k, v in (self.cfg.get("replacements") or {}).items():
                listbox.insert("end", f"{k}  →  {v}")

        def remove_selected():
            sel = listbox.curselection()
            if not sel:
                return
            item_txt = listbox.get(sel[0])
            key = item_txt.split("  →  ")[0]
            repl = self.cfg.get("replacements") or {}
            if key in repl:
                del repl[key]
                save_config(self.cfg)
                refresh_list()
                status_var.set(f"{self.t('learn_removed')} '{key}'")

        bottom_row = tk.Frame(pad_frame, bg="#0F172A")
        bottom_row.pack(fill="x")
        tk.Label(bottom_row, textvariable=status_var, bg="#0F172A", fg="#38BDF8", font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)
        tk.Button(
            bottom_row, text=self.t("learn_remove"), command=remove_selected,
            bg="#334155", fg="#E2E8F0", activebackground="#475569", activeforeground="#FFFFFF",
            relief="flat", font=("Segoe UI", 8), padx=8, pady=4, cursor="hand2",
        ).pack(side="right")

        refresh_list()
        if not original_text.strip():
            wrong_entry.focus_set()

    def open_hotkey_dialog(self):
        if getattr(self, "_hk_win", None) is not None:
            try:
                if self._hk_win.winfo_exists():
                    self._hk_win.lift()
                    self._hk_win.focus_force()
                    return
            except Exception:
                pass

        win = tk.Toplevel(self.root)
        self._hk_win = win
        win.title(self.t("hotkey_title"))
        win.configure(bg="#0F172A")
        win.attributes("-topmost", True)
        win.resizable(False, False)

        w, h = 420, 270
        sx = (win.winfo_screenwidth() - w) // 2
        sy = (win.winfo_screenheight() - h) // 2
        win.geometry(f"{w}x{h}+{sx}+{sy}")

        frame = tk.Frame(win, bg="#0F172A", padx=16, pady=14)
        frame.pack(fill="both", expand=True)

        tk.Label(frame, text=self.t("hotkey_desc"), bg="#0F172A", fg="#E2E8F0", font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
        tk.Label(frame, text=self.t("hotkey_presets"), bg="#0F172A", fg="#94A3B8", font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(8, 4))

        presets_row = tk.Frame(frame, bg="#0F172A")
        presets_row.pack(fill="x", pady=(0, 10))

        hk_var = tk.StringVar(value=self.cfg.get("hotkey", "<alt>+q"))
        status_var = tk.StringVar(value="")

        for label, code in [("F9", "<f9>"), ("F8", "<f8>"), ("Pause", "<pause>"), ("Ctrl+Alt+Space", "<ctrl>+<alt>+<space>"), ("Alt+Q", "<alt>+q")]:
            tk.Button(
                presets_row, text=label, command=lambda c=code: hk_var.set(c),
                bg="#1E293B", fg="#E2E8F0", activebackground="#0284C7", activeforeground="#FFFFFF",
                relief="flat", font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2",
            ).pack(side="left", padx=(0, 6))

        tk.Label(frame, text=self.t("hotkey_custom"), bg="#0F172A", fg="#94A3B8", font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(2, 2))
        entry = tk.Entry(frame, textvariable=hk_var, bg="#1E293B", fg="#FFFFFF", insertbackground="#38BDF8", relief="flat", font=("Segoe UI", 10))
        entry.pack(fill="x", ipady=5)

        def save_hk():
            new_hk = hk_var.get().strip().lower()
            if not new_hk:
                status_var.set(self.t("hotkey_invalid"))
                return
            try:
                # Valida formato com pynput antes de aplicar
                test_listener = keyboard.GlobalHotKeys({new_hk: lambda: None})
                del test_listener
            except Exception:
                status_var.set(self.t("hotkey_invalid"))
                return

            self.cfg["hotkey"] = new_hk
            save_config(self.cfg)
            self._restart_hotkey_listener()
            self.ui_queue.put(("rebuild_ui_lang", None))
            status_var.set(f"{self.t('hotkey_saved')} {self._hotkey_label()}")

        bottom = tk.Frame(frame, bg="#0F172A")
        bottom.pack(fill="x", pady=(14, 0))
        tk.Label(bottom, textvariable=status_var, bg="#0F172A", fg="#38BDF8", font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)
        tk.Button(
            bottom, text=self.t("hotkey_save"), command=save_hk,
            bg="#0284C7", fg="#FFFFFF", activebackground="#0369A1", activeforeground="#FFFFFF",
            relief="flat", font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2",
        ).pack(side="right")

    # --- Fila de eventos da UI ---
    def _process_ui_queue(self):
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "state":
                    self._set_state(payload)
                elif kind == "toggle":
                    self.toggle_recording()
                elif kind == "transcribed":
                    if payload:
                        self.last_text = payload
                        pyperclip.copy(payload)
                        if self.cfg.get("auto_paste", True):
                            self.root.after(90, lambda t=payload: self._do_paste(t))
                        self._set_state("copied")
                        self._beep("done")
                        self.root.after(1600, lambda: self._set_state("idle") if not self.recording else None)
                    else:
                        self._set_state("idle")
                elif kind == "notify":
                    if self.tray_icon is not None:
                        try:
                            self.tray_icon.notify(str(payload), "VoiceType")
                        except Exception:
                            pass
                elif kind == "model_error":
                    self._set_state("error")
                    self._beep("error")
                    if self.tray_icon is not None:
                        try:
                            self.tray_icon.notify("Falha ao baixar/carregar modelo. Clique no botão para detalhes.", "VoiceType - Erro")
                        except Exception:
                            pass
                elif kind == "error":
                    self._set_state("error")
                    self._beep("error")
                    if self.tray_icon is not None:
                        try:
                            self.tray_icon.notify(str(payload), "VoiceType - Erro")
                        except Exception:
                            pass
                    self.root.after(2500, lambda: self._set_state("idle") if self.model is not None else None)
                elif kind == "show_floating":
                    self.show_floating()
                elif kind == "hide_floating":
                    self.hide_floating()
                elif kind == "open_learn":
                    self.open_learn_dialog()
                elif kind == "open_hotkey":
                    self.open_hotkey_dialog()
                elif kind == "rebuild_ui_lang":
                    self._build_popup_menu()
                    if self.tray_icon is not None:
                        try:
                            self.tray_icon.menu = self._build_tray_menu()
                            self.tray_icon.update_menu()
                        except Exception:
                            pass
                elif kind == "quit":
                    self._cleanup_and_exit()
        except queue.Empty:
            pass
        self.root.after(50, self._process_ui_queue)

    # --- Atalho Global ---
    def _start_hotkey_listener(self):
        hotkey = self.cfg.get("hotkey", "<alt>+q")
        try:
            self.hotkey_listener = keyboard.GlobalHotKeys({
                hotkey: lambda: self.ui_queue.put(("toggle", None))
            })
            self.hotkey_listener.daemon = True
            self.hotkey_listener.start()
        except Exception:
            pass

    def _restart_hotkey_listener(self):
        if self.hotkey_listener is not None:
            try:
                self.hotkey_listener.stop()
            except Exception:
                pass
            self.hotkey_listener = None
        self._start_hotkey_listener()

    # --- System Tray ---
    def _build_tray_menu(self) -> pystray.Menu:
        def on_toggle(_icon, _item):
            self.ui_queue.put(("toggle", None))

        def on_show_hide(_icon, _item):
            if self.cfg.get("show_floating", True):
                self.ui_queue.put(("hide_floating", None))
            else:
                self.ui_queue.put(("show_floating", None))

        def on_copy_last(_icon, _item):
            if self.last_text:
                pyperclip.copy(self.last_text)

        def on_open_learn(_icon, _item):
            self.ui_queue.put(("open_learn", None))

        def on_open_hotkey(_icon, _item):
            self.ui_queue.put(("open_hotkey", None))

        def on_toggle_sound(_icon, _item):
            self.cfg["sound_feedback"] = not self.cfg.get("sound_feedback", True)
            save_config(self.cfg)

        def on_toggle_auto_paste(_icon, _item):
            self.cfg["auto_paste"] = not self.cfg.get("auto_paste", True)
            save_config(self.cfg)

        def make_paste_mode_cb(mode_name: str):
            def _cb(_icon, _item):
                self.cfg["paste_mode"] = mode_name
                save_config(self.cfg)
            return _cb

        def is_paste_mode_checked(mode_name: str):
            return lambda _item: self.cfg.get("paste_mode", "clipboard") == mode_name

        def make_speech_lang_cb(lang_code: str):
            def _cb(_icon, _item):
                self.cfg["language"] = lang_code
                save_config(self.cfg)
            return _cb

        def is_speech_lang_checked(lang_code: str):
            return lambda _item: self.cfg.get("language", "auto") == lang_code

        def make_ui_lang_cb(ui_code: str):
            def _cb(_icon, _item):
                self.cfg["ui_language"] = ui_code
                save_config(self.cfg)
                self.ui_queue.put(("rebuild_ui_lang", None))
            return _cb

        def is_ui_lang_checked(ui_code: str):
            return lambda _item: self.cfg.get("ui_language", "en") == ui_code

        def make_model_cb(size_name: str):
            def _cb(_icon, _item):
                threading.Thread(target=self._load_model_worker, args=(size_name,), daemon=True).start()
            return _cb

        def is_model_checked(size_name: str):
            return lambda _item: self.cfg.get("model_size") == size_name

        def on_support(_icon, _item):
            url = (self.cfg.get("support_url") or "").strip()
            if url:
                webbrowser.open(url)

        def on_quit(_icon, _item):
            self.ui_queue.put(("quit", None))

        def _model_exists(size_name: str) -> bool:
            return any(
                os.path.exists(os.path.join(MODELS_DIR, fn))
                for fn in (f"ggml-{size_name}-q8_0.bin", f"ggml-{size_name}-q5_0.bin", f"ggml-{size_name}.bin")
            )

        available_models = [
            (key, label)
            for key, label in [
                ("base", self.t("model_base")),
                ("small", self.t("model_small")),
                ("large-v3-turbo", self.t("model_turbo")),
            ]
            if _model_exists(key)
        ]
        if not available_models:
            available_models = [("small", self.t("model_small"))]

        def make_mic_cb(dev_name: str | None):
            def _cb(_icon, _item):
                self.cfg["device_name"] = dev_name
                self.cfg["device_index"] = None
                save_config(self.cfg)
            return _cb

        def is_mic_checked(dev_name: str | None):
            return lambda _item: (self.cfg.get("device_name") or None) == dev_name

        def mic_menu_items():
            items = [
                pystray.MenuItem(self.t("mic_default"), make_mic_cb(None), checked=is_mic_checked(None)),
                pystray.Menu.SEPARATOR,
            ]
            for _idx, name in self._list_input_devices():
                items.append(pystray.MenuItem(name, make_mic_cb(name), checked=is_mic_checked(name)))
            return items

        menu_items = [
            pystray.MenuItem(f"{self.t('record_toggle')} ({self._hotkey_label()})", on_toggle, default=True),
            pystray.MenuItem(self.t("change_hotkey"), on_open_hotkey),
            pystray.MenuItem(self.t("learn_correction"), on_open_learn),
            pystray.MenuItem(self.t("copy_last"), on_copy_last),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                self.t("microphone"),
                pystray.Menu(mic_menu_items),
            ),
            pystray.MenuItem(
                self.t("show_floating"),
                on_show_hide,
                checked=lambda _item: self.cfg.get("show_floating", True),
            ),
            pystray.MenuItem(
                self.t("auto_paste"),
                on_toggle_auto_paste,
                checked=lambda _item: self.cfg.get("auto_paste", True),
            ),
            pystray.MenuItem(
                self.t("insert_mode"),
                pystray.Menu(
                    pystray.MenuItem(self.t("mode_clipboard"), make_paste_mode_cb("clipboard"), checked=is_paste_mode_checked("clipboard")),
                    pystray.MenuItem(self.t("mode_type"), make_paste_mode_cb("type"), checked=is_paste_mode_checked("type")),
                ),
            ),
            pystray.MenuItem(
                self.t("sound_alerts"),
                on_toggle_sound,
                checked=lambda _item: self.cfg.get("sound_feedback", True),
            ),
            pystray.MenuItem(
                self.t("speech_lang"),
                pystray.Menu(
                    pystray.MenuItem(self.t("lang_auto"), make_speech_lang_cb("auto"), checked=is_speech_lang_checked("auto")),
                    pystray.MenuItem("English", make_speech_lang_cb("en"), checked=is_speech_lang_checked("en")),
                    pystray.MenuItem("Português", make_speech_lang_cb("pt"), checked=is_speech_lang_checked("pt")),
                    pystray.MenuItem("Español", make_speech_lang_cb("es"), checked=is_speech_lang_checked("es")),
                ),
            ),
            pystray.MenuItem(
                self.t("ui_lang"),
                pystray.Menu(
                    pystray.MenuItem("English", make_ui_lang_cb("en"), checked=is_ui_lang_checked("en")),
                    pystray.MenuItem("Português (BR)", make_ui_lang_cb("pt"), checked=is_ui_lang_checked("pt")),
                ),
            ),
            pystray.MenuItem(
                self.t("whisper_model"),
                pystray.Menu(
                    *[
                        pystray.MenuItem(label, make_model_cb(key), checked=is_model_checked(key))
                        for key, label in available_models
                    ]
                ),
            ),
            pystray.Menu.SEPARATOR,
        ]
        if (self.cfg.get("support_url") or "").strip():
            menu_items.append(pystray.MenuItem(self.t("support"), on_support))
        menu_items.append(pystray.MenuItem(self.t("quit"), on_quit))

        return pystray.Menu(*menu_items)

    def _run_tray(self):
        self.tray_icon = pystray.Icon("VoiceType", create_tray_image(self.state), "VoiceType", self._build_tray_menu())
        self.tray_icon.run()

    def show_floating(self):
        self.cfg["show_floating"] = True
        save_config(self.cfg)
        self.root.deiconify()
        self.root.attributes("-topmost", True)

    def hide_floating(self):
        self.cfg["show_floating"] = False
        save_config(self.cfg)
        self.root.withdraw()

    def copy_last_text(self):
        if self.last_text:
            pyperclip.copy(self.last_text)
            self._set_state("copied")
            self.root.after(1200, lambda: self._set_state("idle"))

    def quit_app(self):
        self.ui_queue.put(("quit", None))

    def _cleanup_and_exit(self):
        self.recording = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        if self.hotkey_listener is not None:
            try:
                self.hotkey_listener.stop()
            except Exception:
                pass
        if self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = VoiceTypeApp()
    app.run()
