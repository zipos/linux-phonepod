# linux-phonepod

A local, HomePod-style always-on smart display and voice assistant hub for a Linux phone — built and tested on a Xiaomi Poco X3 NFC (`surya`, Snapdragon 732G, 6 GB RAM) running VibeOS / Debian arm64 with `llama.cpp` (`LFM3-Omni-2B`).

It turns a repurposed phone into a fast, touch-friendly nightstand/desk display with:
- **Always-on double-clap light control** (Hann-windowed FFT spectral + reverb-tolerant valley classifier that rejects whistles, speech, low-frequency thuds, and 3+ impulse bursts)
- **Local wake-word + streaming STT** (`"Hey Hermes"` via `libmoonshine.so` `tiny-streaming-en`, gated by noise-floor VAD + gentle far-field AGC so silence stays near 0% ONNX CPU)
- **Natural local neural TTS** (`Chotu-TTS-v0.3` `af_heart`, ~8× faster than real-time at ~104 MB RSS, isolated in a worker subprocess to avoid ONNX schema collisions)
- **3-tier assistant router** with fast local intents, a 2-turn `LFM3-Omni-2B` tool-calling loop, and optional escalation to a local Hermes Agent profile
- **Rich tool suite**: web search (Brave Search API or SearXNG optional; zero-CAPTCHA DuckDuckGo Instant Answer + Google News RSS + Wikipedia default), multi-day weather forecasts (Home Assistant daily forecast + Open-Meteo for any city), Wikipedia lookup, safe math & unit conversions (`sympy` / `pint`, lazy-loaded), live room status, light control, timers, and display brightness modes
- **Lightweight DRM kiosk UI** (`cog -P drm`, matte industrial desk-display layout, full-width year progress bar, inline SVG weather icon pack, optional live GTFS + GPS departures board, interactive alarm drawer synced with 100% wake light, zero continuous CSS animations, SSE live updates, anti-burn-in pixel drift, button-only optimistic light controls, automatic night dimming, and charging/battery-cap status)

## Architecture

```mermaid
flowchart LR
  Mic["Mic (pw-record 16 kHz)"] --> DSP["audio_dsp.py (FFT Double-Clap + VAD/AGC)"]
  DSP -->|"double-clap"| HA["Home Assistant REST"]
  DSP -->|"speech"| STT["Moonshine STT (tiny-streaming-en)"]
  STT -->|"Hey Hermes"| Router["poco_hub.py 3-Tier Router"]
  Router -->|"Tier 1: instant"| Fast["Local Intents (light, time, timers, current wx)"]
  Router -->|"Tier 2: slot 2 cached"| LLM["llama-server (LFM3-Omni-2B)"]
  LLM <-->|"2-turn tool loop"| Tools["tools.py (web, weather, wiki, calc, room)"]
  Router -->|"Tier 3: memory/HA"| Hermes["Hermes Agent (optional)"]
  Router --> TTS["tts_worker.py (Chotu-TTS-v0.3 af_heart)"]
  TTS --> Spk["Speaker (pw-play + echo mute)"]
  Router <-->|"HTTP + SSE :8765"| UI["cog DRM Kiosk (static/index.html)"]
```

## File layout

| Path | Purpose |
| --- | --- |
| `poco_hub.py` | Main daemon: HTTP/SSE server, audio loop, 3-tier router, HA/backlight/timer orchestration |
| `audio_dsp.py` | `DoubleClapDetector` FFT classifier and `normalize_for_stt` far-field AGC |
| `tools.py` | OpenAI function-calling schemas (`LLM_TOOLS`) and tool executors |
| `transit.py` | Optional generic GTFS static schedule + live GPS vehicle delay departure tracker |
| `tts_worker.py` | Isolated `libvibeos-speech` Chotu-TTS-v0.3 subprocess worker |
| `static/index.html` | Single-file DRM kiosk frontend |
| `deploy/` | Example `env.example`, systemd units, backlight udev rule, slot cache restorer |
| `tests/` | Unit tests for double-clap DSP, tool parsing/math, and weather intent routing |

## Voice tools

| Tool | Description |
| --- | --- |
| `web_search` | Current events, news, prices, facts (Brave API / SearXNG optional, else DDG Instant Answer + Google News RSS + Wikipedia) |
| `get_weather` | Home Assistant daily forecast (`today`, `tomorrow`, weekday, `weekend`, `week`) or Open-Meteo for any city |
| `wikipedia_lookup` | Concise encyclopedia summary via Wikipedia Search + REST API |
| `calculate` | Unit conversions (`17 knots to km/h`, `72 degF to degC`) and safe math (`sqrt(2) * 100`) |
| `get_room_status` | Light state, next alarm, timers, phone battery, sunrise/sunset, focus mode, display battery & RAM |
| `control_light` | Turn on/off, toggle, or dim bedroom light (`1–100%`) |
| `set_timer` / `cancel_timer` | Local countdown timers with chime + spoken alert |
| `set_display_mode` | Display backlight mode (`auto`, `dim`, `bright`) |
| `ask_hermes_agent` | Delegate persistent memory, todos, or advanced Home Assistant tasks to Hermes Agent |

## HTTP API (`127.0.0.1:8765`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/state` | Current JSON state snapshot |
| `GET` | `/api/events` | Server-Sent Events live state stream |
| `POST` | `/api/light` | `{"action": "on"\|"off"\|"toggle", "brightness_pct": 1..100}` |
| `POST` | `/api/listen` | Trigger voice listening manually |
| `POST` | `/api/stop` | Stop active speech or listening |
| `POST` | `/api/display` | `{"wake": true}` and/or `{"mode": "auto"\|"dim"\|"bright"}` |
| `POST` | `/api/timer/cancel` | Cancel active timers |
| `POST` | `/api/alarm` | Configure persistent alarm & full-blast wake light (`enabled`, `hour`, `minute`, `full_blast_light`, `sync_ha_alarm_light`, `repeat_daily`) |
| `POST` | `/api/alarm/dismiss` | Stop ringing alarm |
| `POST` | `/api/alarm/snooze` | Snooze ringing alarm (`{"minutes": 9}`) |
| `POST` | `/api/transit/refresh` | Force refresh live GTFS departure countdowns |
| `POST` | `/api/chat` | `{"text": "...", "speak": false}` |
| `POST` | `/api/clap-test` | Trigger the double-clap light toggle path |

Non-`/api/` GET paths serve `index.html` as an SPA fallback; `/favicon.ico` returns `204`.

## Setup

### 1. System dependencies (Debian arm64 / VibeOS)

```bash
sudo apt-get install --no-install-recommends \
  python3-numpy python3-sympy python3-pint python3-dateutil \
  pipewire-bin cog curl
```

You also need `llama-server` serving `LFM3-Omni-2B` (see `deploy/llama-lfm3.service`), VibeOS's `libmoonshine.so` + `tiny-streaming-en` model, and `libvibeos-speech-1.so.0` + `chotu_tts_v0_3_fp32.onnx` (`af_heart`).

### 2. Install files & config

```bash
sudo mkdir -p /opt/poco-hub /etc/poco-hub
sudo cp poco_hub.py audio_dsp.py tools.py tts_worker.py /opt/poco-hub/
sudo cp static/index.html /home/user/kiosk/index.html
sudo cp deploy/env.example /etc/poco-hub/env
sudo chmod 640 /etc/poco-hub/env
sudo chown root:user /etc/poco-hub/env
# Edit /etc/poco-hub/env with your Home Assistant URL/token and entity IDs.
```

### 3. Install systemd units & backlight udev rule

```bash
sudo cp deploy/90-poco-backlight.rules /etc/udev/rules.d/
sudo cp deploy/poco-hub.service deploy/poco-kiosk.service /etc/systemd/system/
sudo mkdir -p /etc/systemd/system/poco-kiosk.service.d
sudo cp deploy/poco-kiosk-after-hub.conf /etc/systemd/system/poco-kiosk.service.d/after-hub.conf
sudo cp deploy/llama-lfm3.service /etc/systemd/system/
sudo cp deploy/poco-llm-restore-cache /usr/local/bin/
sudo chmod +x /usr/local/bin/poco-llm-restore-cache
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo systemctl daemon-reload
sudo systemctl enable --now llama-lfm3 poco-hub poco-kiosk
```

## Measured benchmarks & resource footprint (Poco X3 NFC, Snapdragon 732G, 6 GB RAM)

| Component | Measured Result |
| --- | --- |
| `llama-server` (`LFM3-Omni-2B-Q4_0` + `mmproj`, 6t pinned `0xfc` CPUs 2–7) | `pp128 = 59.9 t/s`, `tg64 = 9.5 t/s` (vs `2.8 t/s` on 8t due to big.LITTLE contention); `0%` idle CPU |
| Disk KV/conv slot cache (`slot-2.bin`, 35 MiB) | `~955 ms` warm Turn-1 prompt eval (`cache=804`) |
| TTS (`Chotu-TTS-v0.3` `af_heart`, 24 kHz, isolated subprocess) | `104 MB` RSS, `~8×` faster than real-time (`425 ms` for `3.38 s` audio), `0%` idle CPU |
| STT (`libmoonshine.so` `tiny-streaming-en`, energy-VAD gated) | `~0%` ONNX CPU during silence |
| Kiosk (`cog -P drm`, no Wayland compositor, zero CSS animations) | `~0%` idle `WPEWebProcess` CPU |
| Total memory (4-slot `llama-server` + kiosk + STT + TTS resident) | `~1.6 GiB` RAM still available |
| 24/7 desk charging (`qcom_smbx` float-voltage cap) | `4.00 V` (~60% SoC, ~32–34 °C) |

## Hardware notes (Poco X3 NFC / `surya`)

- Pin `llama-server` to CPUs 2–7 (`0xfc`, 6 threads) and `poco-hub` to CPUs 0–1 to avoid big.LITTLE contention.
- Keep `qcom_smbx` float-voltage capped (e.g. `max_voltage_mv=4000`) when plugged in 24/7.
- The kiosk uses `cog -P drm` directly without a Wayland compositor and keeps animations static so `WPEWebProcess` stays near 0% idle CPU.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
