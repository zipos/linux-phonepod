#!/usr/bin/env python3
"""Standalone Chotu-TTS-v0.3 (Kokoro-82M af_heart distilled) neural TTS worker.

Runs in its own process to isolate libvibeos-speech's system libonnxruntime.so.1.23
from libmoonshine.so's bundled libonnxruntime.so.1 (avoids duplicate ONNX schema errors).
Reads JSON lines from stdin: {"id": <int>, "text": "<str>", "speed": <float>}
Writes JSON lines to stdout: {"id": <int>, "ok": true, "wav": "<path>", "sr": <int>, "dur": <float>, "synth_ms": <float>}
"""

import ctypes
import json
import os
import re
import sys
import time
import wave
import numpy as np

MODEL_PATH = os.environ.get(
    "POCO_TTS_MODEL", "/home/user/llm/tts/chotu-tts/chotu_tts_v0_3_fp32.onnx"
).encode("utf-8")
VOICE_NAME = os.environ.get("POCO_TTS_VOICE", "af_heart").encode("utf-8")
TTS_THREADS = int(os.environ.get("POCO_TTS_THREADS", "2"))
OUT_WAV = os.environ.get("POCO_TTS_WAV", "/run/user/1000/poco-tts.wav")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"`{1,3}[^`]*`{1,3}", " ", text)
    text = text.replace("°C", " degrees Celsius").replace("°F", " degrees Fahrenheit")
    text = re.sub(r"\bkm/h\b", " kilometers per hour", text, flags=re.IGNORECASE)
    text = text.replace("%", " percent")
    text = re.sub(r"[*_~#>|]+", " ", text)
    text = re.sub(r"\bX3\b", "X 3", text)
    text = re.sub(r"\bLFM3\b", "L F M 3", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_voice():
    lib = ctypes.CDLL("/usr/lib/aarch64-linux-gnu/libvibeos-speech-1.so.0")
    glib = ctypes.CDLL("libglib-2.0.so.0")
    glib.g_free.argtypes = [ctypes.c_void_p]

    lib.dictate_voice_load.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.dictate_voice_load.restype = ctypes.c_void_p
    lib.dictate_voice_get_rate.argtypes = [ctypes.c_void_p]
    lib.dictate_voice_get_rate.restype = ctypes.c_int
    lib.dictate_voice_speak.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.dictate_voice_speak.restype = ctypes.POINTER(ctypes.c_float)
    lib.dictate_voice_free.argtypes = [ctypes.c_void_p]

    # Silence harmless duplicate ONNX schema stderr chatter
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    err = ctypes.c_void_p(None)
    try:
        voice = lib.dictate_voice_load(MODEL_PATH, VOICE_NAME, TTS_THREADS, ctypes.byref(err))
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)

    if not voice:
        raise RuntimeError("Failed to load Chotu-TTS voice model")
    rate = lib.dictate_voice_get_rate(voice)
    return lib, glib, voice, rate


def main():
    t0 = time.monotonic()
    lib, glib, voice, rate = load_voice()
    print(json.dumps({
        "ready": True,
        "engine": "chotu-tts",
        "voice": VOICE_NAME.decode("utf-8"),
        "rate": rate,
        "load_ms": round((time.monotonic() - t0) * 1000, 1),
    }), flush=True)

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
            continue

        req_id = req.get("id")
        if req.get("cmd") == "quit":
            break

        text = clean_for_speech(str(req.get("text", "")))
        speed = float(req.get("speed", 1.0))
        if not text:
            print(json.dumps({"id": req_id, "ok": False, "error": "empty"}), flush=True)
            continue

        n = ctypes.c_size_t(0)
        err = ctypes.c_void_p(None)
        ts = time.monotonic()
        buf = lib.dictate_voice_speak(voice, text.encode("utf-8"), speed, ctypes.byref(n), ctypes.byref(err))
        synth_ms = (time.monotonic() - ts) * 1000.0

        if not buf or n.value == 0:
            print(json.dumps({"id": req_id, "ok": False, "error": "synth_failed"}), flush=True)
            continue

        try:
            arr = np.ctypeslib.as_array(buf, shape=(n.value,)).copy()
        finally:
            glib.g_free(buf)

        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 0.95:
            arr = arr * (0.92 / peak)
        elif 0.01 < peak < 0.55:
            arr = arr * (0.78 / peak)
        pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)

        tmp_path = OUT_WAV + ".tmp"
        with wave.open(tmp_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm16.tobytes())
        os.replace(tmp_path, OUT_WAV)

        dur = n.value / float(rate)
        print(json.dumps({
            "id": req_id,
            "ok": True,
            "wav": OUT_WAV,
            "sr": rate,
            "dur": round(dur, 3),
            "synth_ms": round(synth_ms, 1),
        }), flush=True)

    lib.dictate_voice_free(voice)


if __name__ == "__main__":
    main()
