#!/usr/bin/env python3
"""Poco X3 Local Room Hub: always-on double-clap light control, Moonshine 'Hey Hermes'
wake-word + STT, Chotu-TTS-v0.3 neural TTS, 3-tier local router (fast intents /
LFM3-Omni-2B with web search & room tools / Hermes Agent), backlight auto-dimmer,
and SSE backend for the cog DRM always-on display.
"""

from __future__ import annotations

import collections
import ctypes
import datetime
import http.server
import json
import logging
import os
import queue
import re
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from audio_dsp import (
    FRAME_BYTES,
    PRE_ROLL_FRAMES,
    SAMPLE_RATE,
    DoubleClapDetector,
    normalize_for_stt,
)
from tools import (
    ACTION_TOOLS,
    LLM_TOOLS,
    TOOL_STATUS_LABELS,
    execute_tool,
    format_forecast_entries,
    get_weather,
    humanize_weather,
    is_current_local_weather_query,
    parse_weather_query,
    select_forecast_dates,
    web_search,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("poco-hub")

# ---- Configuration (loaded from env / /etc/poco-hub/env) ----
HTTP_HOST = os.environ.get("POCO_HUB_HOST", "127.0.0.1")
HTTP_PORT = int(os.environ.get("POCO_HUB_PORT", "8765"))
_DEFAULT_KIOSK = Path("/home/user/kiosk/index.html")
_FALLBACK_KIOSK = Path(__file__).resolve().parent / "static" / "index.html"
KIOSK_HTML = Path(
    os.environ.get(
        "POCO_KIOSK_HTML",
        str(_DEFAULT_KIOSK if _DEFAULT_KIOSK.exists() else _FALLBACK_KIOSK),
    )
)

HA_URL = os.environ.get("HASS_URL", "http://homeassistant.local:8123").rstrip("/")
HA_TOKEN = os.environ.get("HASS_TOKEN", "").strip()
HA_LIGHT_ENTITY = os.environ.get("HA_LIGHT_ENTITY", "light.bedroom")
HA_WEATHER_ENTITY = os.environ.get("HA_WEATHER_ENTITY", "weather.forecast_home")
HA_ALARM_ENTITY = os.environ.get("HA_ALARM_ENTITY", "")
HA_HOME_ENTITY = os.environ.get("HA_HOME_ENTITY", "")
HA_PHONE_BATT_ENTITY = os.environ.get("HA_PHONE_BATT_ENTITY", "")
HA_PHONE_BATT_STATE_ENTITY = os.environ.get("HA_PHONE_BATT_STATE_ENTITY", "")
HA_SUN_RISING_ENTITY = os.environ.get("HA_SUN_RISING_ENTITY", "sensor.sun_next_rising")
HA_SUN_SETTING_ENTITY = os.environ.get("HA_SUN_SETTING_ENTITY", "sensor.sun_next_setting")
HA_FOCUS_BLOCKED_ENTITY = os.environ.get("HA_FOCUS_BLOCKED_ENTITY", "")
HA_FOCUS_MODE_ENTITY = os.environ.get("HA_FOCUS_MODE_ENTITY", "")

LLM_URL = os.environ.get("POCO_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLM_HEALTH_URL = os.environ.get("POCO_LLM_HEALTH_URL", "http://127.0.0.1:8080/health")
LLM_MODEL = os.environ.get("POCO_LLM_MODEL", "lfm3-omni-2b")
LLM_SLOT = int(os.environ.get("POCO_LLM_SLOT", "2"))

HERMES_API_URL = os.environ.get("HERMES_API_URL", "").strip()
HERMES_API_KEY = os.environ.get("HERMES_API_KEY", "").strip()
HERMES_MODEL = os.environ.get("HERMES_MODEL", "default").strip() or "default"

MOONSHINE_LIB = os.environ.get("POCO_MOONSHINE_LIB", "/usr/lib/vibeos-dictate/libmoonshine.so")
MOONSHINE_MODEL_DIR = os.environ.get(
    "POCO_MOONSHINE_MODEL", "/usr/share/vibeos-dictate/models/tiny-streaming-en"
).encode("utf-8")
MOONSHINE_ARCH_TINY_STREAMING = 2
SOUNDS_DIR = Path(os.environ.get("POCO_SOUNDS_DIR", "/usr/share/vibeos-dictate/sounds"))
TTS_WORKER = Path(os.environ.get("POCO_TTS_WORKER", str(Path(__file__).resolve().parent / "tts_worker.py")))

BACKLIGHT_DIR = Path(os.environ.get("POCO_BACKLIGHT_DIR", "/sys/class/backlight/backlight"))
NIGHT_START_HOUR = int(os.environ.get("POCO_NIGHT_START_HOUR", "23"))
NIGHT_END_MIN = int(os.environ.get("POCO_NIGHT_END_MIN", str(7 * 60 + 30)))  # 07:30
BRIGHT_NIGHT = int(os.environ.get("POCO_BRIGHT_NIGHT", "280"))
BRIGHT_WAKE = int(os.environ.get("POCO_BRIGHT_WAKE", "1000"))
BRIGHT_DAY = int(os.environ.get("POCO_BRIGHT_DAY", "1106"))
BRIGHT_HIGH = int(os.environ.get("POCO_BRIGHT_HIGH", "2400"))

READY_STATUS = 'Ready · Say "Hey Hermes" or double-clap'
HISTORY_TTL_S = 90.0
HISTORY_MAX_MSGS = 4  # 2 user/assistant pairs

WAKE_RE = re.compile(
    r"\b(?:hey|hi|ok|okay|yo|a)\s*[,.]?\s*"
    r"(?:hermes'?s?|hermis|hermez|hermies|herma|hermus|herme|hermas|herms|herman|hermit|"
    r"hermès|harass|her\s+miss|her\s+mess|her\s+maze|hair\s+miss|hair\s+mess)\b[\s,.!?:;-]*",
    re.IGNORECASE,
)
WAKE_LIKE_LOG_RE = re.compile(r"\b(?:hey|hi|ok|okay|herm\w*|harass)\b", re.IGNORECASE)

WEB_SEARCH_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:search(?:\s+the\s+web)?\s+for|google|look\s+up)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)

# Exact static prompt prefix so slot 2 KV/conv cache hits on every call.
LLM_SYSTEM_PROMPT = os.environ.get(
    "POCO_SYSTEM_PROMPT",
    "You are Hermes, a fast, helpful voice assistant running locally on the LFM3-Omni-2B "
    "model on a Poco X3 room display. Reply in 1-2 short, natural spoken sentences with no "
    "markdown, no bullet lists, and no emojis. Use tools for web search, weather forecasts, "
    "Wikipedia facts, math or unit conversions, room status, light control, timers, display "
    "mode, or Hermes Agent tasks. Never mention light brightness, weather, or alarms unless "
    "the user specifically asks about them.",
)

HERMES_ESCALATE_RE = re.compile(
    r"\b(?:ask\s+hermes|hermes\s+agent|remember\s+that|save\s+a\s+note|recall|what\s+do\s+you\s+remember|"
    r"check\s+(?:my\s+)?(?:memory|notes|todo|tasks)|add\s+(?:a\s+)?(?:todo|task)|"
    r"list\s+(?:all\s+)?(?:home\s+assistant\s+)?entities|all\s+sensors|home\s+assistant\s+status)\b",
    re.IGNORECASE,
)


def _read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return default


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 6.0,
) -> Any:
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))


def _clean_reply(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
    text = re.sub(r"<function=.*?</function>", "", text, flags=re.S)
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fmt_local_hhmm(iso_str: str) -> str | None:
    if not iso_str or iso_str in ("unavailable", "unknown"):
        return None
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone()
        return dt.strftime("%H:%M")
    except Exception:
        return None


# ---- Moonshine ctypes bindings ----
class _TranscriptLine(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("start_time", ctypes.c_float),
        ("duration", ctypes.c_float),
        ("id", ctypes.c_uint64),
        ("is_complete", ctypes.c_int8),
        ("is_updated", ctypes.c_int8),
        ("is_new", ctypes.c_int8),
        ("has_text_changed", ctypes.c_int8),
        ("have_speakers_changed", ctypes.c_int8),
        ("speaker_spans", ctypes.c_void_p),
        ("speaker_span_count", ctypes.c_uint64),
        ("last_transcription_latency_ms", ctypes.c_uint32),
        ("words", ctypes.c_void_p),
        ("word_count", ctypes.c_uint64),
    ]


class _Transcript(ctypes.Structure):
    _fields_ = [("lines", ctypes.POINTER(_TranscriptLine)), ("line_count", ctypes.c_uint64)]


class MoonshineSTT:
    def __init__(self) -> None:
        self.ms = ctypes.CDLL(MOONSHINE_LIB)
        self.ms.moonshine_get_version.restype = ctypes.c_int32
        self.ms.moonshine_load_transcriber_from_files.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
        ]
        self.ms.moonshine_load_transcriber_from_files.restype = ctypes.c_int32
        self.ms.moonshine_transcriber_set_keyterms.argtypes = [ctypes.c_int32, ctypes.c_char_p]
        self.ms.moonshine_transcriber_set_keyterms.restype = ctypes.c_int32
        self.ms.moonshine_create_stream.argtypes = [ctypes.c_int32, ctypes.c_uint32]
        self.ms.moonshine_create_stream.restype = ctypes.c_int32
        self.ms.moonshine_start_stream.argtypes = [ctypes.c_int32, ctypes.c_int32]
        self.ms.moonshine_start_stream.restype = ctypes.c_int32
        self.ms.moonshine_transcribe_add_audio_to_stream.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint32,
        ]
        self.ms.moonshine_transcribe_add_audio_to_stream.restype = ctypes.c_int32
        self.ms.moonshine_transcribe_stream.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_Transcript)),
        ]
        self.ms.moonshine_transcribe_stream.restype = ctypes.c_int32
        self.ms.moonshine_stop_stream.argtypes = [ctypes.c_int32, ctypes.c_int32]
        self.ms.moonshine_free_stream.argtypes = [ctypes.c_int32, ctypes.c_int32]
        self.ms.moonshine_free_transcriber.argtypes = [ctypes.c_int32]

        t0 = time.monotonic()
        self.handle = self.ms.moonshine_load_transcriber_from_files(
            MOONSHINE_MODEL_DIR, MOONSHINE_ARCH_TINY_STREAMING, None, 0, self.ms.moonshine_get_version()
        )
        if self.handle < 0:
            raise RuntimeError(f"Moonshine load failed: {self.handle}")
        self.ms.moonshine_transcriber_set_keyterms(
            self.handle,
            b"Hermes,Hey Hermes,Hi Hermes,Okay Hermes,light,lights,dim,bright,brightness,"
            b"weather,forecast,tomorrow,Monday,search,google,Wikipedia,convert,timer,alarm,stop,cancel,sunrise,sunset",
        )
        self.stream: int | None = None
        log.info("Moonshine tiny-streaming-en loaded in %.0f ms", (time.monotonic() - t0) * 1000)

    def start_stream(self) -> None:
        self.end_stream()
        sh = self.ms.moonshine_create_stream(self.handle, 0)
        if sh < 0:
            raise RuntimeError(f"Moonshine create_stream failed: {sh}")
        self.ms.moonshine_start_stream(self.handle, sh)
        self.stream = sh

    def add_audio(self, pcm_f32: np.ndarray) -> None:
        if self.stream is None or pcm_f32.size == 0:
            return
        arr = np.ascontiguousarray(pcm_f32, dtype=np.float32)
        self.ms.moonshine_transcribe_add_audio_to_stream(
            self.handle, self.stream, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            arr.size, SAMPLE_RATE, 0,
        )

    def get_text(self, force: bool = False) -> str:
        if self.stream is None:
            return ""
        tr = ctypes.POINTER(_Transcript)()
        flags = 1 if force else 0
        rc = self.ms.moonshine_transcribe_stream(self.handle, self.stream, flags, ctypes.byref(tr))
        if rc != 0 or not tr or tr.contents.line_count == 0:
            return ""
        parts = []
        for i in range(tr.contents.line_count):
            t = tr.contents.lines[i].text
            if t:
                s = t.decode("utf-8", errors="ignore").strip()
                if s:
                    parts.append(s)
        return " ".join(parts).strip()

    def end_stream(self) -> None:
        if self.stream is not None:
            try:
                self.ms.moonshine_stop_stream(self.handle, self.stream)
                self.ms.moonshine_free_stream(self.handle, self.stream)
            finally:
                self.stream = None

    def close(self) -> None:
        self.end_stream()
        if self.handle >= 0:
            self.ms.moonshine_free_transcriber(self.handle)
            self.handle = -1


# ---- Chotu-TTS-v0.3 Client (isolated subprocess with read timeout) ----
class TTSClient:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._next_id = 1
        self._start()

    def _start(self) -> None:
        if not TTS_WORKER.exists():
            log.warning("TTS worker missing at %s", TTS_WORKER)
            return
        env = os.environ.copy()
        self._proc = subprocess.Popen(
            [sys.executable, str(TTS_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        if self._proc.stdout:
            ready, _, _ = select.select([self._proc.stdout], [], [], 20.0)
            line = self._proc.stdout.readline() if ready else ""
            log.info("TTS worker started: %s", line.strip() or "<timeout>")

    def _restart_unlocked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None
        self._start()

    def synth(self, text: str, speed: float = 1.0, timeout_s: float = 15.0) -> str | None:
        with self._lock:
            if not self._proc or self._proc.poll() is not None:
                self._start()
            if not self._proc or not self._proc.stdin or not self._proc.stdout:
                return None
            rid = self._next_id
            self._next_id += 1
            try:
                self._proc.stdin.write(json.dumps({"id": rid, "text": text, "speed": speed}) + "\n")
                self._proc.stdin.flush()
                ready, _, _ = select.select([self._proc.stdout], [], [], timeout_s)
                if not ready:
                    log.warning("TTS worker timed out after %.0fs; restarting", timeout_s)
                    self._restart_unlocked()
                    return None
                line = self._proc.stdout.readline()
                if not line:
                    log.warning("TTS worker returned EOF; restarting")
                    self._restart_unlocked()
                    return None
                res = json.loads(line)
                if res.get("ok"):
                    log.info("TTS synth %.2fs in %.0f ms", res.get("dur", 0), res.get("synth_ms", 0))
                    return res.get("wav")
            except Exception as exc:
                log.warning("TTS synth error: %s", exc)
                self._restart_unlocked()
            return None

    def close(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write('{"cmd":"quit"}\n')
                        self._proc.stdin.flush()
                    self._proc.wait(timeout=2)
                except Exception:
                    self._proc.kill()
            self._proc = None


# ---- Main Hub State & Orchestrator ----
class PocoHub:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.subscribers: list[queue.Queue[str]] = []

        self.state: dict[str, Any] = {
            "mode": "idle",  # idle | waking | listening | thinking | speaking | alarm
            "status_text": "Starting voice engine...",
            "transcript": "",
            "reply": "",
            "last_event": "",
            "clap_flash": 0,
            "light": {
                "entity_id": HA_LIGHT_ENTITY,
                "state": "unknown",
                "brightness_pct": 0,
                "reachable": False,
            },
            "weather": {"state": "unknown", "temp": None, "unit": "°C"},
            "alarm": {"state": "unavailable", "label": "No alarm"},
            "home": {"present": None},
            "display": {"mode": "auto", "brightness": BRIGHT_DAY, "max_brightness": 4095},
            "timers": [],  # [{id, label, end_ts, remaining_s}]
            "sys": {
                "llm_ok": False,
                "hermes_configured": bool(HERMES_API_KEY and HERMES_API_URL),
                "ha_configured": bool(HA_TOKEN),
                "batt_pct": None,
                "batt_v": None,
                "batt_ma": None,
                "batt_temp_c": None,
                "batt_status": "",
                "batt_state": "",
                "charger_online": None,
                "mem_avail_mb": None,
            },
        }

        self._timers: list[dict[str, Any]] = []
        self._timer_seq = 1
        self._display_wake_until = 0.0
        self._mute_mic_until = 0.0
        self._play_lock = threading.Lock()
        self._play_proc: subprocess.Popen | None = None
        self._manual_listen_req = threading.Event()
        self._cancel_req = threading.Event()
        self._cancel_listen_req = threading.Event()
        self._cmd_queue: queue.Queue[str] = queue.Queue()
        self._llm_lock = threading.Lock()
        self._threads: list[threading.Thread] = []

        # Light race protection
        self._light_lock = threading.Lock()
        self._light_seq = 0
        self._light_set_at = 0.0
        self._light_refresh_timer: threading.Timer | None = None

        # Short rolling chat history (auto-expires after HISTORY_TTL_S)
        self._history: list[dict[str, str]] = []
        self._history_at = 0.0

        # Auto-reset transient status lines (e.g. double-clap notice)
        self._status_epoch = 0

        self.tts: TTSClient | None = None
        self.stt: MoonshineSTT | None = None
        self.clap = DoubleClapDetector()

        self._init_backlight()

    # ---- SSE pub/sub ----
    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=32)
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.time()
            timers = [
                {
                    "id": t["id"],
                    "label": t["label"],
                    "end_ts": t["end_ts"],
                    "remaining_s": max(0, int(round(t["end_ts"] - now))),
                }
                for t in self._timers
            ]
            snap = json.loads(json.dumps(self.state))
            snap["timers"] = timers
            return snap

    def broadcast(self) -> None:
        payload = json.dumps(self.snapshot())
        with self.lock:
            dead = []
            for q in self.subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(payload)
                    except Exception:
                        dead.append(q)
            for q in dead:
                self.subscribers.remove(q)

    def set_ui(self, **kwargs: Any) -> None:
        with self.lock:
            if "status_text" in kwargs or "mode" in kwargs:
                self._status_epoch += 1
            self.state.update(kwargs)
        self.broadcast()

    def _schedule_status_reset(self, delay_s: float = 3.0) -> None:
        with self.lock:
            epoch = self._status_epoch

        def _reset() -> None:
            with self.lock:
                if self._status_epoch != epoch or self.state["mode"] != "idle":
                    return
                self.state["status_text"] = READY_STATUS
                self._status_epoch += 1
            self.broadcast()

        t = threading.Timer(delay_s, _reset)
        t.daemon = True
        t.start()

    # ---- Backlight ----
    def _init_backlight(self) -> None:
        mx = _read_text(BACKLIGHT_DIR / "max_brightness", "4095")
        cur = _read_text(BACKLIGHT_DIR / "brightness", str(BRIGHT_DAY))
        try:
            self.state["display"]["max_brightness"] = int(mx)
            self.state["display"]["brightness"] = int(cur)
        except ValueError:
            pass

    def _is_night_now(self) -> bool:
        now = datetime.datetime.now()
        mins = now.hour * 60 + now.minute
        return now.hour >= NIGHT_START_HOUR or mins < NIGHT_END_MIN

    def _apply_backlight(self, value: int) -> None:
        mx = self.state["display"]["max_brightness"]
        value = max(40, min(mx, int(value)))
        try:
            (BACKLIGHT_DIR / "brightness").write_text(f"{value}\n")
        except OSError:
            pass
        if self.state["display"]["brightness"] != value:
            with self.lock:
                self.state["display"]["brightness"] = value
            self.broadcast()

    def wake_display(self, hold_s: float = 45.0) -> None:
        self._display_wake_until = max(self._display_wake_until, time.monotonic() + hold_s)
        self.update_backlight()

    def set_display_mode(self, mode: str) -> None:
        if mode not in ("auto", "dim", "bright"):
            return
        with self.lock:
            self.state["display"]["mode"] = mode
        if mode == "auto":
            self._display_wake_until = 0.0
        self.update_backlight()
        self.broadcast()

    def update_backlight(self) -> None:
        mode = self.state["display"]["mode"]
        if mode == "dim":
            target = BRIGHT_NIGHT
        elif mode == "bright":
            target = BRIGHT_HIGH
        else:
            if self._is_night_now():
                target = BRIGHT_WAKE if time.monotonic() < self._display_wake_until else BRIGHT_NIGHT
            else:
                target = BRIGHT_DAY
        self._apply_backlight(target)

    # ---- Audio playback (with mic echo mute) ----
    def stop_speaking(self) -> None:
        self._cancel_req.set()
        self._cancel_listen_req.set()
        with self._play_lock:
            if self._play_proc and self._play_proc.poll() is None:
                self._play_proc.terminate()
                self._play_proc = None
        self.set_ui(mode="idle", status_text=READY_STATUS)

    def _play_file(self, path: str, mute_tail: float = 0.35) -> None:
        if not os.path.exists(path):
            return
        with self._play_lock:
            self._mute_mic_until = time.monotonic() + 30.0
            try:
                proc = subprocess.Popen(
                    ["pw-play", path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._play_proc = proc
            except Exception as exc:
                log.warning("pw-play failed: %s", exc)
                self._mute_mic_until = time.monotonic() + mute_tail
                return
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            with self._play_lock:
                if self._play_proc is proc:
                    self._play_proc = None
            self._mute_mic_until = time.monotonic() + mute_tail

    def play_chime(self, name: str) -> None:
        p = SOUNDS_DIR / name
        if p.exists():
            self._play_file(str(p), mute_tail=0.25)

    def play_chime_async(self, name: str, mute_tail: float = 0.15) -> None:
        p = SOUNDS_DIR / name
        if not p.exists():
            return
        # Pre-set mute immediately so audio loop discards frames without blocking
        self._mute_mic_until = time.monotonic() + 2.0
        threading.Thread(
            target=self._play_file, args=(str(p), mute_tail), daemon=True
        ).start()

    def speak(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.set_ui(mode="speaking", reply=text, status_text="Speaking...")
        wav = self.tts.synth(text) if self.tts else None
        if wav and not self._cancel_req.is_set():
            self._play_file(wav, mute_tail=0.40)
        self.set_ui(mode="idle", status_text=READY_STATUS)

    # ---- Home Assistant ----
    def _ha_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {HA_TOKEN}"}

    def ha_get_state(self, entity_id: str) -> dict | None:
        if not HA_TOKEN or not entity_id:
            return None
        try:
            return _http_json(f"{HA_URL}/api/states/{entity_id}", headers=self._ha_headers(), timeout=4.0)
        except Exception as exc:
            log.debug("HA GET %s failed: %s", entity_id, exc)
            return None

    def ha_call_service(self, domain: str, service: str, data: dict) -> bool:
        if not HA_TOKEN:
            log.warning("HA_TOKEN not configured")
            return False
        try:
            _http_json(
                f"{HA_URL}/api/services/{domain}/{service}",
                method="POST",
                payload=data,
                headers=self._ha_headers(),
                timeout=6.0,
            )
            return True
        except Exception as exc:
            log.warning("HA service %s.%s failed: %s", domain, service, exc)
            return False

    def get_ha_weather(self, day: str = "today") -> str | None:
        if not HA_TOKEN or not HA_WEATHER_ENTITY:
            return None
        s_day = (day or "today").strip().lower()
        wx_st = self.ha_get_state(HA_WEATHER_ENTITY)
        fc_entries: list[dict[str, Any]] = []
        try:
            resp = _http_json(
                f"{HA_URL}/api/services/weather/get_forecasts?return_response=true",
                method="POST",
                payload={"entity_id": HA_WEATHER_ENTITY, "type": "daily"},
                headers=self._ha_headers(),
                timeout=5.0,
            )
            raw_list = (
                ((resp or {}).get("service_response") or {})
                .get(HA_WEATHER_ENTITY, {})
                .get("forecast", [])
            )
            for item in raw_list:
                dt_raw = item.get("datetime")
                if not dt_raw:
                    continue
                d = datetime.datetime.fromisoformat(str(dt_raw).replace("Z", "+00:00")).astimezone().date()
                fc_entries.append({
                    "date": d,
                    "cond": item.get("condition", "unknown"),
                    "high": item.get("temperature"),
                    "low": item.get("templow"),
                    "precip": item.get("precipitation"),
                    "wind": item.get("wind_speed"),
                })
        except Exception as exc:
            log.debug("HA daily forecast failed: %s", exc)

        if s_day in ("", "now", "current", "today") and wx_st:
            attrs = wx_st.get("attributes") or {}
            cond = humanize_weather(str(wx_st.get("state", "unknown")))
            temp = attrs.get("temperature")
            msg = f"Currently {temp} degrees and {cond}" if temp is not None else f"Currently {cond}"
            today_e = next((e for e in fc_entries if e["date"] == datetime.date.today()), None)
            if today_e and today_e["high"] is not None and today_e["low"] is not None:
                msg += f", today's high is {today_e['high']} and low is {today_e['low']}"
            return msg + "."

        if fc_entries:
            dates = select_forecast_dates(day)
            formatted = format_forecast_entries(fc_entries, "Home forecast:", dates)
            if formatted:
                return formatted
        return None

    def get_room_status_summary(self) -> str:
        parts: list[str] = []
        light = self.state["light"]
        if light.get("state") == "on":
            parts.append(f"Light is on at {light.get('brightness_pct', 100)} percent.")
        elif light.get("state") == "off":
            parts.append("Light is off.")

        if self.state["home"]["present"] is True:
            parts.append("Presence shows home.")
        elif self.state["home"]["present"] is False:
            parts.append("Presence shows away.")

        lbl = self.state["alarm"]["label"]
        parts.append("No alarm set." if lbl == "No alarm" else f"Next alarm {lbl}.")

        with self.lock:
            t_count = len(self._timers)
            if t_count:
                rem = max(0, int(round(self._timers[0]["end_ts"] - time.time())))
                m, s = divmod(rem, 60)
                parts.append(f"{t_count} timer running, {m} minutes {s} seconds left." if m else f"{t_count} timer running, {s} seconds left.")

        if HA_PHONE_BATT_ENTITY:
            pb = self.ha_get_state(HA_PHONE_BATT_ENTITY)
            if pb and pb.get("state") not in ("unavailable", "unknown", ""):
                ps = ""
                if HA_PHONE_BATT_STATE_ENTITY:
                    pbs = self.ha_get_state(HA_PHONE_BATT_STATE_ENTITY)
                    if pbs and pbs.get("state") not in ("unavailable", "unknown", ""):
                        ps = f", {pbs['state']}"
                parts.append(f"Phone battery {pb['state']} percent{ps}.")

        sr = self.ha_get_state(HA_SUN_RISING_ENTITY) if HA_SUN_RISING_ENTITY else None
        ss = self.ha_get_state(HA_SUN_SETTING_ENTITY) if HA_SUN_SETTING_ENTITY else None
        sr_t = _fmt_local_hhmm(str((sr or {}).get("state") or ""))
        ss_t = _fmt_local_hhmm(str((ss or {}).get("state") or ""))
        if sr_t and ss_t:
            parts.append(f"Next sunrise {sr_t}, sunset {ss_t}.")
        elif sr_t:
            parts.append(f"Next sunrise {sr_t}.")
        elif ss_t:
            parts.append(f"Next sunset {ss_t}.")

        if HA_FOCUS_BLOCKED_ENTITY:
            fb = self.ha_get_state(HA_FOCUS_BLOCKED_ENTITY)
            fm = self.ha_get_state(HA_FOCUS_MODE_ENTITY) if HA_FOCUS_MODE_ENTITY else None
            if fb and fb.get("state") in ("on", "off"):
                mode_s = f" ({fm['state']} mode)" if fm and fm.get("state") not in ("unavailable", "unknown", "") else ""
                parts.append(f"Focus blocking is {fb['state']}{mode_s}.")

        sys_s = self.state["sys"]
        if sys_s.get("batt_pct") is not None:
            b_state = sys_s.get("batt_state") or "unknown"
            b_extra = f", {sys_s['batt_v']} volts" if sys_s.get("batt_v") is not None else ""
            parts.append(f"Display battery {sys_s['batt_pct']} percent, {b_state}{b_extra}.")
        if sys_s.get("mem_avail_mb") is not None:
            parts.append(f"{sys_s['mem_avail_mb']} megabytes RAM free.")

        return " ".join(parts)

    def refresh_ha_state(self) -> None:
        if not HA_TOKEN:
            return
        changed = False
        # Avoid yanking the slider back while a drag/update is settling in Home Assistant
        if (time.monotonic() - self._light_set_at) >= 2.2:
            light_st = self.ha_get_state(HA_LIGHT_ENTITY)
            if light_st:
                st = light_st.get("state", "unknown")
                attrs = light_st.get("attributes") or {}
                b = attrs.get("brightness")
                pct = int(round(b * 100 / 255)) if isinstance(b, (int, float)) else (100 if st == "on" else 0)
                new_light = {
                    "entity_id": HA_LIGHT_ENTITY,
                    "state": st,
                    "brightness_pct": pct,
                    "reachable": st not in ("unavailable", "unknown"),
                }
                if new_light != self.state["light"]:
                    with self.lock:
                        self.state["light"] = new_light
                    changed = True

        wx = self.ha_get_state(HA_WEATHER_ENTITY)
        if wx:
            attrs = wx.get("attributes") or {}
            new_wx = {
                "state": wx.get("state", "unknown"),
                "temp": attrs.get("temperature"),
                "unit": attrs.get("temperature_unit", "°C"),
            }
            if new_wx != self.state["weather"]:
                with self.lock:
                    self.state["weather"] = new_wx
                changed = True

        if HA_ALARM_ENTITY:
            al = self.ha_get_state(HA_ALARM_ENTITY)
            if al:
                raw_st = al.get("state", "unavailable")
                label = "No alarm"
                if raw_st not in ("unavailable", "unknown", ""):
                    try:
                        dt = datetime.datetime.fromisoformat(raw_st.replace("Z", "+00:00")).astimezone()
                        label = dt.strftime("%a %H:%M")
                    except Exception:
                        label = raw_st[:16]
                new_al = {"state": raw_st, "label": label}
                if new_al != self.state["alarm"]:
                    with self.lock:
                        self.state["alarm"] = new_al
                    changed = True

        if HA_HOME_ENTITY:
            hm = self.ha_get_state(HA_HOME_ENTITY)
            if hm:
                present = hm.get("state") == "on"
                if self.state["home"]["present"] != present:
                    with self.lock:
                        self.state["home"]["present"] = present
                    changed = True

        if changed:
            self.broadcast()

    def _schedule_light_refresh(self, delay_s: float = 1.6) -> None:
        with self.lock:
            if self._light_refresh_timer is not None:
                self._light_refresh_timer.cancel()
            t = threading.Timer(delay_s, self.refresh_ha_state)
            t.daemon = True
            self._light_refresh_timer = t
            t.start()

    def control_light(self, action: str, brightness_pct: int | None = None) -> tuple[bool, str]:
        with self.lock:
            self._light_seq += 1
            my_seq = self._light_seq
            self._light_set_at = time.monotonic()

            if action == "toggle":
                cur_on = self.state["light"]["state"] == "on"
                self.state["light"]["state"] = "off" if cur_on else "on"
                if not cur_on and not self.state["light"].get("brightness_pct"):
                    self.state["light"]["brightness_pct"] = 100
            elif action == "off":
                self.state["light"]["state"] = "off"
            else:
                self.state["light"]["state"] = "on"
                if brightness_pct is not None:
                    brightness_pct = max(1, min(100, int(brightness_pct)))
                    self.state["light"]["brightness_pct"] = brightness_pct
        self.broadcast()

        with self._light_lock:
            # Skip stale commands superseded by a newer drag/tap event
            if my_seq < self._light_seq:
                return True, ""

            if action == "toggle":
                ok = self.ha_call_service("light", "toggle", {"entity_id": HA_LIGHT_ENTITY})
                msg = "Toggled the light." if ok else "Couldn't reach the light."
            elif action == "off":
                ok = self.ha_call_service("light", "turn_off", {"entity_id": HA_LIGHT_ENTITY})
                msg = "Light off." if ok else "Couldn't reach the light."
            else:
                data: dict[str, Any] = {"entity_id": HA_LIGHT_ENTITY}
                if brightness_pct is not None:
                    data["brightness_pct"] = brightness_pct
                ok = self.ha_call_service("light", "turn_on", data)
                msg = (
                    f"Light set to {brightness_pct} percent." if brightness_pct is not None else "Light on."
                ) if ok else "Couldn't reach the light."

            with self.lock:
                self._light_set_at = time.monotonic()

        self._schedule_light_refresh(1.6)
        return ok, msg

    # ---- System stats ----
    def refresh_sys_state(self) -> None:
        llm_ok = False
        try:
            with urllib.request.urlopen(LLM_HEALTH_URL, timeout=1.5) as r:
                llm_ok = r.status == 200
        except Exception:
            llm_ok = False

        pct = _read_text(Path("/sys/class/power_supply/qcom_qg/capacity"))
        v_uv = _read_text(Path("/sys/class/power_supply/qcom_qg/voltage_now"))
        i_ua = _read_text(Path("/sys/class/power_supply/qcom_qg/current_now"))
        t_dc = _read_text(Path("/sys/class/power_supply/qcom_qg/temp"))
        chg = _read_text(Path("/sys/class/power_supply/pm8150b-charger/status"))
        online_raw = _read_text(Path("/sys/class/power_supply/pm8150b-charger/online"))

        batt_v = round(int(v_uv) / 1e6, 2) if v_uv.isdigit() else None
        batt_ma = round(int(i_ua) / 1000) if i_ua.lstrip("-").isdigit() else None
        charger_online = (online_raw == "1") if online_raw in ("0", "1") else None
        if charger_online is True:
            if batt_v is not None and batt_v >= 3.98 and batt_ma is not None and abs(batt_ma) < 120:
                batt_state = "capped"
            else:
                batt_state = "charging"
        elif charger_online is False:
            batt_state = "discharging"
        else:
            batt_state = chg.lower() if chg else ""

        mem_avail = None
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1]) // 1024
                    break
        except Exception:
            pass

        new_sys = {
            "llm_ok": llm_ok,
            "hermes_configured": bool(HERMES_API_KEY and HERMES_API_URL),
            "ha_configured": bool(HA_TOKEN),
            "batt_pct": int(pct) if pct.isdigit() else None,
            "batt_v": batt_v,
            "batt_ma": batt_ma,
            "batt_temp_c": round(int(t_dc) / 10.0, 1) if t_dc.lstrip("-").isdigit() else None,
            "batt_status": chg,
            "batt_state": batt_state,
            "charger_online": charger_online,
            "mem_avail_mb": mem_avail,
        }
        if new_sys != self.state["sys"]:
            with self.lock:
                self.state["sys"] = new_sys
            self.broadcast()

    # ---- Timers ----
    def add_timer(self, seconds: int, label: str = "Timer") -> str:
        seconds = max(1, min(86400, int(seconds)))
        tid = self._timer_seq
        self._timer_seq += 1
        with self.lock:
            self._timers.append({"id": tid, "label": label or "Timer", "end_ts": time.time() + seconds})
        self.broadcast()
        if seconds >= 3600:
            h, rem = divmod(seconds, 3600)
            m = rem // 60
            return f"Timer set for {h} hour{'s' if h != 1 else ''}{f' and {m} minutes' if m else ''}."
        if seconds >= 60:
            m, s = divmod(seconds, 60)
            return f"Timer set for {m} minute{'s' if m != 1 else ''}{f' and {s} seconds' if s else ''}."
        return f"Timer set for {seconds} seconds."

    def cancel_timers(self) -> str:
        with self.lock:
            had = len(self._timers)
            self._timers.clear()
        self.broadcast()
        return "Timer cancelled." if had else "No active timers."

    # ---- Tier 1: instant local intents (<30 ms) ----
    def _try_fast_intent(self, text: str) -> str | None:
        s = re.sub(r"[^a-z0-9%\s:]", " ", text.lower())
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            return "Yes?"

        if s in ("stop", "cancel", "never mind", "nevermind", "quiet", "shut up", "be quiet"):
            self.cancel_timers()
            return "Okay."

        # Light percentage
        m = re.search(r"\b(?:light|lights|lamp|bulb)\b.*?\b(\d{1,3})\s*(?:%|percent)\b", s)
        if not m:
            m = re.search(r"\b(?:dim|set|brightness)\b.*?\b(\d{1,3})\s*(?:%|percent)\b", s)
        if m:
            pct = max(1, min(100, int(m.group(1))))
            _, msg = self.control_light("on", pct)
            return msg

        if re.search(r"\b(turn\s+off|switch\s+off|shut\s+off|kill)\s+(the\s+)?(room\s+|bedroom\s+)?(light|lights|lamp|bulb)\b", s) or s in ("lights off", "light off"):
            _, msg = self.control_light("off")
            return msg

        if re.search(r"\b(turn\s+on|switch\s+on)\s+(the\s+)?(room\s+|bedroom\s+)?(light|lights|lamp|bulb)\b", s) or s in ("lights on", "light on"):
            _, msg = self.control_light("on")
            return msg

        if re.search(r"\btoggle\s+(the\s+)?(room\s+|bedroom\s+)?(light|lights|lamp|bulb)\b", s):
            _, msg = self.control_light("toggle")
            return msg

        if re.search(r"\bdim\s+(the\s+)?(room\s+|bedroom\s+)?(light|lights|lamp|bulb)\b", s):
            cur = self.state["light"]["brightness_pct"] or 60
            new_pct = max(10, cur - 30) if self.state["light"]["state"] == "on" else 25
            _, msg = self.control_light("on", new_pct)
            return msg

        if re.search(r"\b(brighten|full\s+brightness|max\s+brightness)\b", s):
            _, msg = self.control_light("on", 100)
            return msg

        # Screen brightness / night mode
        if re.search(r"\b(night\s+mode\s+on|dim\s+(the\s+)?(screen|display))\b", s):
            self.set_display_mode("dim")
            return "Display dimmed."
        if re.search(r"\b(night\s+mode\s+off|brighten\s+(the\s+)?(screen|display)|display\s+bright)\b", s):
            self.set_display_mode("bright")
            return "Display brightened."
        if re.search(r"\b(auto\s+(screen|display|brightness))\b", s):
            self.set_display_mode("auto")
            return "Display set to auto."

        # Time & date
        if re.search(r"\bwhat\s+(time|is\s+the\s+time)\b|\bwhat s\s+the\s+time\b", s):
            return f"It's {datetime.datetime.now().strftime('%H:%M')}."
        if re.search(r"\bwhat\s+(day|date)\b|\bwhat s\s+the\s+date\b", s):
            return f"It's {datetime.datetime.now().strftime('%A, %B %-d')}."

        # Weather (strictly current local weather only; forecasts & other cities go to get_weather tool)
        if is_current_local_weather_query(s):
            wx = self.state["weather"]
            cond = humanize_weather(wx.get("state", "unknown"))
            if wx.get("temp") is not None:
                return f"It's {wx['temp']} degrees and {cond}."
            return f"Weather is {cond}."

        # Next alarm
        if re.search(r"\b(next\s+alarm|when\s+is\s+my\s+alarm)\b", s):
            lbl = self.state["alarm"]["label"]
            return "You don't have an alarm set." if lbl == "No alarm" else f"Your next alarm is {lbl}."

        # Timers
        if re.search(r"\bcancel\s+(?:the\s+|all\s+)?timers?\b|\bstop\s+(?:the\s+)?timer\b", s):
            return self.cancel_timers()
        if re.search(r"\b(timer\s+left|how\s+long.*timer|time\s+left)\b", s):
            with self.lock:
                if not self._timers:
                    return "No timer is running."
                rem = max(0, int(round(self._timers[0]["end_ts"] - time.time())))
            m, sec = divmod(rem, 60)
            return f"{m} minutes and {sec} seconds left." if m else f"{sec} seconds left."
        tm = re.search(
            r"\btimer\s+(?:for\s+)?(\d+|a|an|one|two|three|five|ten|fifteen|twenty|thirty)\s*"
            r"(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)\b",
            s,
        )
        if tm:
            word_nums = {
                "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "five": 5,
                "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30,
            }
            n = word_nums.get(tm.group(1), None)
            if n is None:
                n = int(tm.group(1))
            unit = tm.group(2)
            mult = 3600 if unit.startswith(("hour", "hr")) else (60 if unit.startswith("min") else 1)
            return self.add_timer(n * mult)

        return None

    # ---- Tier 3: Local Hermes Agent ----
    def _ask_hermes(self, prompt: str) -> str:
        if not HERMES_API_KEY or not HERMES_API_URL:
            return "Hermes Agent isn't configured yet."
        try:
            res = _http_json(
                HERMES_API_URL,
                method="POST",
                payload={
                    "model": HERMES_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 120,
                    "temperature": 0.2,
                },
                headers={"Authorization": f"Bearer {HERMES_API_KEY}"},
                timeout=90.0,
            )
            msg = res["choices"][0]["message"].get("content") or ""
            return _clean_reply(msg) or "Done."
        except Exception as exc:
            log.warning("Hermes agent error: %s", exc)
            return "Sorry, I couldn't reach Hermes Agent."

    # ---- Tier 2: Fast local LFM3-Omni-2B (slot 2 cached, 2-turn tool loop) ----
    def _get_active_history(self) -> list[dict[str, str]]:
        if (time.monotonic() - self._history_at) > HISTORY_TTL_S:
            self._history.clear()
        return list(self._history)

    def _record_history(self, user_text: str, reply: str) -> None:
        if not user_text or not reply:
            return
        now = time.monotonic()
        if (now - self._history_at) > HISTORY_TTL_S:
            self._history.clear()
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": reply})
        if len(self._history) > HISTORY_MAX_MSGS:
            self._history = self._history[-HISTORY_MAX_MSGS:]
        self._history_at = now

    def _synthesize_with_tool_context(self, user_text: str, tool_name: str, tool_result: str) -> str:
        now_str = datetime.datetime.now().strftime("%A, %Y-%m-%d %H:%M")
        call_id = "call_direct_1"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": f"[Now: {now_str}] {user_text}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps({"query": user_text})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": tool_result},
        ]
        body = {
            "model": LLM_MODEL,
            "messages": messages,
            "tools": LLM_TOOLS,
            "tool_choice": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 110,
            "temperature": 0.15,
            "id_slot": LLM_SLOT,
            "cache_prompt": True,
        }
        try:
            res = _http_json(LLM_URL, method="POST", payload=body, timeout=45.0)
            timings = res.get("timings") or {}
            log.info(
                "LFM3 synth (%s) slot=%d cache=%s prompt=%s pp=%.0fms tg=%.1ft/s",
                tool_name,
                LLM_SLOT,
                timings.get("cache_n"),
                timings.get("prompt_n"),
                timings.get("prompt_ms", 0),
                timings.get("predicted_per_second", 0),
            )
            ans = _clean_reply(res["choices"][0]["message"].get("content") or "")
            if ans:
                return ans
        except Exception as exc:
            log.warning("LFM3 Turn 2 synthesis error: %s", exc)
        return tool_result.split("\n", 1)[0][:240].strip()

    def _ask_lfm3(self, user_text: str) -> str:
        now_str = datetime.datetime.now().strftime("%A, %Y-%m-%d %H:%M")
        messages: list[dict[str, Any]] = [{"role": "system", "content": LLM_SYSTEM_PROMPT}]
        messages.extend(self._get_active_history())
        messages.append({"role": "user", "content": f"[Now: {now_str}] {user_text}"})

        body = {
            "model": LLM_MODEL,
            "messages": messages,
            "tools": LLM_TOOLS,
            "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 128,
            "temperature": 0.1,
            "id_slot": LLM_SLOT,
            "cache_prompt": True,
        }
        try:
            res = _http_json(LLM_URL, method="POST", payload=body, timeout=45.0)
        except Exception as exc:
            log.warning("Local LLM error: %s", exc)
            return "The local model isn't responding right now."

        choice = res["choices"][0]["message"]
        tcs = choice.get("tool_calls") or []
        timings = res.get("timings") or {}
        log.info(
            "LFM3 t1 slot=%d cache=%s prompt=%s pp=%.0fms tg=%.1ft/s tools=%d",
            LLM_SLOT,
            timings.get("cache_n"),
            timings.get("prompt_n"),
            timings.get("prompt_ms", 0),
            timings.get("predicted_per_second", 0),
            len(tcs),
        )
        if not tcs:
            reply = _clean_reply(choice.get("content") or "") or "Sorry, I didn't catch that."
            self._record_history(user_text, reply)
            return reply

        tcs = tcs[:2]
        parsed_calls: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
        for tc in tcs:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
            parsed_calls.append((tc, name, args))

        all_actions = all(name in ACTION_TOOLS for _, name, _ in parsed_calls)
        outputs: list[str] = []
        tool_messages: list[dict[str, Any]] = []

        # Execute tool calls AFTER Turn-1 HTTP response from LFM3 is closed (avoids deadlock if escalating to Hermes)
        for idx, (tc, name, args) in enumerate(parsed_calls):
            status_lbl = TOOL_STATUS_LABELS.get(name)
            if status_lbl:
                self.set_ui(status_text=status_lbl)
            log.info("Executing tool %s(%s)", name, json.dumps(args)[:180])
            out = execute_tool(
                name,
                args,
                user_text=user_text,
                hub=self,
                ha_weather_fn=self.get_ha_weather,
            )
            outputs.append(out)
            tool_messages.append({
                "role": "tool",
                "tool_call_id": str(tc.get("id") or f"call_{idx}"),
                "content": out,
            })

        if all_actions:
            reply = " ".join(o for o in outputs if o).strip() or "Done."
            self._history.clear()
            return reply

        # Turn 2: feed info tool outputs back to LFM3 for concise spoken answer
        self.set_ui(status_text="Thinking...")
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": choice.get("content") or "",
            "tool_calls": [tc for tc, _, _ in parsed_calls],
        }
        messages.append(assistant_msg)
        messages.extend(tool_messages)

        body2 = {
            "model": LLM_MODEL,
            "messages": messages,
            "tools": LLM_TOOLS,
            "tool_choice": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 110,
            "temperature": 0.15,
            "id_slot": LLM_SLOT,
            "cache_prompt": True,
        }
        try:
            res2 = _http_json(LLM_URL, method="POST", payload=body2, timeout=45.0)
            timings2 = res2.get("timings") or {}
            log.info(
                "LFM3 t2 slot=%d cache=%s prompt=%s pp=%.0fms tg=%.1ft/s",
                LLM_SLOT,
                timings2.get("cache_n"),
                timings2.get("prompt_n"),
                timings2.get("prompt_ms", 0),
                timings2.get("predicted_per_second", 0),
            )
            reply = _clean_reply(res2["choices"][0]["message"].get("content") or "")
            if reply:
                self._history.clear()
                return reply
        except Exception as exc:
            log.warning("LFM3 Turn 2 error: %s", exc)

        fallback = _clean_reply(outputs[0]) if outputs else "Done."
        self._history.clear()
        return fallback

    def handle_command(self, text: str, speak_reply: bool = True) -> str:
        text = (text or "").strip()
        self._cancel_req.clear()
        self.wake_display(45.0)
        if not text:
            self.set_ui(mode="idle", status_text=READY_STATUS)
            return ""

        self.set_ui(mode="thinking", transcript=text, status_text="Thinking...", last_event=f"cmd:{text[:48]}")
        log.info("Command received: %r", text)

        reply = self._try_fast_intent(text)
        if reply is not None:
            log.info("Fast intent reply: %r", reply)
        elif (wq := parse_weather_query(text)):
            loc, day = wq
            self.set_ui(status_text=TOOL_STATUS_LABELS["get_weather"])
            log.info("Deterministic weather: location=%r day=%r", loc, day)
            reply = get_weather(loc, day, ha_weather_fn=self.get_ha_weather)
            self._history.clear()
            log.info("Weather reply: %r", reply)
        elif (ws_match := WEB_SEARCH_PREFIX_RE.match(text)):
            query = ws_match.group(1).strip()
            self.set_ui(status_text=TOOL_STATUS_LABELS["web_search"])
            log.info("Direct web search: %r", query)
            sr = web_search(query)
            with self._llm_lock:
                self.set_ui(status_text="Thinking...")
                reply = self._synthesize_with_tool_context(text, "web_search", sr)
            self._history.clear()
            log.info("Web search reply: %r", reply)
        elif HERMES_ESCALATE_RE.search(text):
            with self._llm_lock:
                self.set_ui(status_text=TOOL_STATUS_LABELS["ask_hermes_agent"])
                reply = self._ask_hermes(text)
            self._history.clear()
            log.info("Hermes reply: %r", reply)
        else:
            with self._llm_lock:
                reply = self._ask_lfm3(text)
            log.info("LFM3 reply: %r", reply)

        if speak_reply and not self._cancel_req.is_set():
            self.speak(reply)
        else:
            self.set_ui(mode="idle", reply=reply, status_text=READY_STATUS)
        return reply

    def on_double_clap(self) -> None:
        log.info("DOUBLE CLAP detected -> toggling %s", HA_LIGHT_ENTITY)
        self.wake_display(30.0)
        with self.lock:
            self._status_epoch += 1
            self.state["clap_flash"] = self.state["clap_flash"] + 1
            self.state["transcript"] = ""
            self.state["last_event"] = "Double clap · Toggled light"
            self.state["status_text"] = "Double clap · Light toggled"
        self.broadcast()
        self._schedule_status_reset(3.0)
        threading.Thread(target=self.control_light, args=("toggle",), daemon=True).start()
        threading.Thread(target=self.play_chime, args=("agent-tick.wav",), daemon=True).start()

    # ---- Background worker loops ----
    def _command_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                cmd = self._cmd_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self.handle_command(cmd, speak_reply=True)

    def _poller_loop(self) -> None:
        tick = 0
        while not self.stop_event.is_set():
            fired = []
            now = time.time()
            with self.lock:
                still = []
                for t in self._timers:
                    if t["end_ts"] <= now:
                        fired.append(t)
                    else:
                        still.append(t)
                if fired:
                    self._timers = still
            for t in fired:
                log.info("Timer fired: %s", t["label"])
                self.wake_display(60.0)
                self.set_ui(mode="alarm", status_text=f"{t['label']} done!", reply=f"{t['label']} is up!")
                self.play_chime("agent-done.wav")
                self.speak(f"Your {t['label'].lower()} is done.")

            if tick % 12 == 0:
                self.refresh_ha_state()
                self.refresh_sys_state()
                self.update_backlight()
            tick += 1
            self.stop_event.wait(1.0)

    @staticmethod
    def _read_exact(stream, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def _open_pw_record(self) -> tuple[subprocess.Popen, str]:
        """Start pw-record streaming 16kHz mono s16 PCM and detect AU/WAV/raw header."""
        proc = subprocess.Popen(
            ["pw-record", "--rate=16000", "--channels=1", "--format=s16", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        assert proc.stdout is not None
        hdr = self._read_exact(proc.stdout, 4)
        endian = "<"
        if hdr == b".snd":
            rest = self._read_exact(proc.stdout, 20)
            offset = struct.unpack(">I", rest[0:4])[0]
            if offset > 24:
                self._read_exact(proc.stdout, offset - 24)
            endian = ">"
            log.info("pw-record stream: AU header (offset=%d, big-endian s16)", offset)
        elif hdr == b"RIFF":
            self._read_exact(proc.stdout, 40)
            endian = "<"
            log.info("pw-record stream: WAV header (little-endian s16)")
        else:
            log.info("pw-record stream: raw header=%r (little-endian s16)", hdr)
        return proc, endian

    def _audio_loop(self) -> None:
        while not self.stop_event.is_set():
            proc = None
            try:
                proc, endian = self._open_pw_record()
                assert proc.stdout is not None
                dtype = ">i2" if endian == ">" else "<i2"
                pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=PRE_ROLL_FRAMES)
                vstate = "idle"  # idle | waking | listening
                waiting_chime = False
                loud_streak = 0
                silent_frames = 0
                utter_frames = 0
                stream_frames = 0
                stt_since_check = 0
                last_partial = ""
                chime_played = False
                stt_ref_rms = 0.02

                while not self.stop_event.is_set():
                    if self._cancel_listen_req.is_set():
                        self._cancel_listen_req.clear()
                        if vstate != "idle" or waiting_chime:
                            if self.stt:
                                self.stt.end_stream()
                            vstate = "idle"
                            waiting_chime = False
                            pre_roll.clear()
                            loud_streak = 0
                            last_partial = ""

                    if self._manual_listen_req.is_set():
                        self._manual_listen_req.clear()
                        self._cancel_listen_req.clear()
                        self._cancel_req.set()
                        with self._play_lock:
                            if self._play_proc and self._play_proc.poll() is None:
                                self._play_proc.terminate()
                                self._play_proc = None
                        self.wake_display(45.0)
                        if self.stt:
                            self.stt.end_stream()
                        self.play_chime_async("agent-listening.wav", mute_tail=0.12)
                        vstate = "listening"
                        waiting_chime = True
                        silent_frames = 0
                        utter_frames = 0
                        stream_frames = 0
                        stt_since_check = 0
                        last_partial = ""
                        chime_played = True
                        stt_ref_rms = 0.02
                        self.set_ui(mode="listening", transcript="", status_text="Listening...")
                        continue

                    raw = self._read_exact(proc.stdout, FRAME_BYTES)
                    if len(raw) < FRAME_BYTES:
                        log.warning("pw-record EOF/short read (%d bytes), restarting", len(raw))
                        break
                    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32) / 32768.0
                    now = time.monotonic()

                    # Mute clap + wake-word during speaker playback (+ tail) while continuously draining pipe
                    if now < self._mute_mic_until:
                        pre_roll.clear()
                        loud_streak = 0
                        self.clap.reset()
                        continue

                    if waiting_chime:
                        waiting_chime = False
                        if self.stt:
                            self.stt.start_stream()
                        silent_frames = 0
                        utter_frames = 0
                        stream_frames = 0
                        stt_since_check = 0
                        last_partial = ""
                        stt_ref_rms = 0.02
                        continue

                    # Double-clap runs in idle/waking (strict FFT spectral DSP)
                    if vstate != "listening":
                        if self.clap.feed(samples, now):
                            if vstate == "waking" and self.stt:
                                self.stt.end_stream()
                                vstate = "idle"
                            pre_roll.clear()
                            loud_streak = 0
                            self.on_double_clap()
                            continue

                    rms = float(np.sqrt(np.mean(samples * samples)))
                    speech_thresh = max(0.009, 2.6 * self.clap.noise_rms)
                    is_loud = rms >= speech_thresh
                    recent_clap_impulse = (now - self.clap.last_impulse_t) < 0.18

                    if vstate == "idle":
                        pre_roll.append(samples)
                        if is_loud and not recent_clap_impulse:
                            loud_streak += 1
                            if loud_streak >= 3 and self.stt:
                                self.stt.start_stream()
                                if pre_roll:
                                    pr_all = np.concatenate(list(pre_roll))
                                    stt_ref_rms = max(float(np.sqrt(np.mean(pr_all * pr_all))), 0.016)
                                    for pr in pre_roll:
                                        self.stt.add_audio(normalize_for_stt(pr, stt_ref_rms))
                                vstate = "waking"
                                silent_frames = 0
                                utter_frames = 0
                                stream_frames = len(pre_roll)
                                stt_since_check = 0
                                last_partial = ""
                                chime_played = False
                                loud_streak = 0
                        else:
                            loud_streak = 0
                        continue

                    if not self.stt:
                        vstate = "idle"
                        continue

                    if is_loud:
                        stt_ref_rms = 0.88 * stt_ref_rms + 0.12 * rms
                        silent_frames = 0
                    else:
                        silent_frames += 1

                    self.stt.add_audio(normalize_for_stt(samples, stt_ref_rms))
                    stream_frames += 1
                    stt_since_check += 1
                    utter_frames += 1

                    if stt_since_check >= 12:
                        stt_since_check = 0
                        text = self.stt.get_text(force=False)
                        if text and text != last_partial:
                            last_partial = text
                            if vstate == "waking":
                                m = WAKE_RE.search(text)
                                if m:
                                    vstate = "listening"
                                    utter_frames = 0
                                    rem = text[m.end():].strip()
                                    log.info("Wake word heard! raw=%r rem=%r", text, rem)
                                    self.wake_display(45.0)
                                    self.set_ui(mode="listening", transcript=rem, status_text="Listening...")
                            else:
                                m = WAKE_RE.search(text)
                                disp = text[m.end():].strip() if (m and not chime_played) else text
                                self.set_ui(transcript=disp)

                    if vstate == "waking":
                        if silent_frames >= 40 or stream_frames >= 350:
                            text = self.stt.get_text(force=True)
                            m = WAKE_RE.search(text) if text else None
                            if m:
                                rem = text[m.end():].strip()
                                log.info("Wake word caught on final pass: %r", text)
                                self.stt.end_stream()
                                if rem:
                                    vstate = "idle"
                                    self.play_chime_async("agent-tick.wav", mute_tail=0.15)
                                    self._cmd_queue.put(rem)
                                else:
                                    self.wake_display(45.0)
                                    self.play_chime_async("agent-listening.wav", mute_tail=0.12)
                                    vstate = "listening"
                                    waiting_chime = True
                                    silent_frames = 0
                                    utter_frames = 0
                                    stream_frames = 0
                                    stt_since_check = 0
                                    last_partial = ""
                                    chime_played = True
                                    self.set_ui(mode="listening", transcript="", status_text="Listening...")
                            else:
                                if text:
                                    if WAKE_LIKE_LOG_RE.search(text):
                                        log.info("Waking ignored: %r", text)
                                    else:
                                        log.debug("Waking ignored: %r", text)
                                self.stt.end_stream()
                                vstate = "idle"
                    else:
                        cur_m = WAKE_RE.search(last_partial) if (last_partial and not chime_played) else None
                        cur_rem = last_partial[cur_m.end():].strip() if cur_m else (last_partial if chime_played else "")

                        # Faster chime handoff (320 ms pause) so follow-up speech isn't clipped
                        if not chime_played and not cur_rem and silent_frames >= 16:
                            self.stt.end_stream()
                            self.play_chime_async("agent-listening.wav", mute_tail=0.12)
                            waiting_chime = True
                            silent_frames = 0
                            utter_frames = 0
                            stream_frames = 0
                            last_partial = ""
                            chime_played = True
                            self.set_ui(mode="listening", transcript="", status_text="Listening...")
                            continue

                        done_speech = bool(cur_rem) and silent_frames >= 35
                        no_speech_timeout = (not cur_rem) and chime_played and utter_frames >= 325
                        max_len = utter_frames >= 500
                        if done_speech or no_speech_timeout or max_len:
                            final_text = self.stt.get_text(force=True) or last_partial
                            self.stt.end_stream()
                            vstate = "idle"
                            if not chime_played:
                                m = WAKE_RE.search(final_text)
                                cmd_text = final_text[m.end():].strip() if m else final_text.strip()
                            else:
                                cmd_text = final_text.strip()
                            cmd_text = re.sub(r"^\s*[,.:;-]+\s*", "", cmd_text).strip()
                            if cmd_text:
                                self.play_chime_async("agent-tick.wav", mute_tail=0.15)
                                self._cmd_queue.put(cmd_text)
                            else:
                                self.set_ui(mode="idle", status_text=READY_STATUS)
            except Exception as exc:
                log.exception("Audio loop error: %s", exc)
            finally:
                if self.stt:
                    self.stt.end_stream()
                if proc:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        proc.kill()
            if not self.stop_event.is_set():
                time.sleep(1.5)

    def _init_engines_and_start(self) -> None:
        try:
            self.refresh_ha_state()
            self.refresh_sys_state()
        except Exception as exc:
            log.warning("Initial state refresh error: %s", exc)
        try:
            self.tts = TTSClient()
        except Exception as exc:
            log.exception("TTS init failed: %s", exc)
        try:
            self.stt = MoonshineSTT()
        except Exception as exc:
            log.exception("Moonshine STT init failed: %s", exc)
        if self.stop_event.is_set():
            return
        self.set_ui(mode="idle", status_text=READY_STATUS)
        t_audio = threading.Thread(target=self._audio_loop, name="audio", daemon=True)
        self._threads.append(t_audio)
        t_audio.start()

    def start(self) -> None:
        self._threads = [
            threading.Thread(target=self._command_loop, name="cmd", daemon=True),
            threading.Thread(target=self._poller_loop, name="poll", daemon=True),
            threading.Thread(target=self._init_engines_and_start, name="init", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.stop_speaking()
        with self.lock:
            if self._light_refresh_timer is not None:
                self._light_refresh_timer.cancel()
        if self.stt:
            self.stt.close()
        if self.tts:
            self.tts.close()


# ---- HTTP + SSE Server ----
def make_handler(hub: PocoHub):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            try:
                code = int(args[1]) if len(args) >= 2 else 0
            except (TypeError, ValueError):
                code = 0
            if code >= 400:
                log.warning("HTTP %s", fmt % args)

        def _send_json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path == "/favicon.ico":
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/api/state":
                    self._send_json(200, hub.snapshot())
                    return
                if path == "/api/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    q = hub.subscribe()
                    try:
                        self.wfile.write(f"data: {json.dumps(hub.snapshot())}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        while not hub.stop_event.is_set():
                            try:
                                msg = q.get(timeout=20.0)
                                self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                    finally:
                        hub.unsubscribe(q)
                    return
                if path.startswith("/api/"):
                    self._send_json(404, {"error": "not found"})
                    return
                # SPA fallback: never leave cog stuck on a 404 page
                body = KIOSK_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception:
                self._send_json(400, {"error": "bad json"})
                return

            if path == "/api/light":
                hub.wake_display(30.0)
                action = body.get("action", "toggle")
                bp = body.get("brightness_pct")
                ok, msg = hub.control_light(action, int(bp) if bp is not None else None)
                self._send_json(200 if ok else 502, {"ok": ok, "message": msg, "light": hub.snapshot()["light"]})
                return
            if path == "/api/listen":
                hub._manual_listen_req.set()
                self._send_json(200, {"ok": True})
                return
            if path == "/api/stop":
                hub.stop_speaking()
                self._send_json(200, {"ok": True})
                return
            if path == "/api/display":
                if body.get("wake"):
                    hub.wake_display(45.0)
                if "mode" in body:
                    hub.set_display_mode(body["mode"])
                self._send_json(200, {"ok": True, "display": hub.snapshot()["display"]})
                return
            if path == "/api/timer/cancel":
                msg = hub.cancel_timers()
                self._send_json(200, {"ok": True, "message": msg})
                return
            if path == "/api/chat":
                text = str(body.get("text", "")).strip()
                speak = bool(body.get("speak", False))
                reply = hub.handle_command(text, speak_reply=speak)
                self._send_json(200, {"ok": True, "reply": reply})
                return
            if path == "/api/clap-test":
                hub.on_double_clap()
                self._send_json(200, {"ok": True})
                return
            self._send_json(404, {"error": "not found"})

    return Handler


def main() -> None:
    hub = PocoHub()
    hub.start()
    server = http.server.ThreadingHTTPServer((HTTP_HOST, HTTP_PORT), make_handler(hub))
    server.daemon_threads = True

    def _sig(_signum, _frame):
        log.info("Shutting down poco-hub...")
        hub.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    log.info("poco-hub listening on http://%s:%d", HTTP_HOST, HTTP_PORT)
    server.serve_forever()


if __name__ == "__main__":
    main()
