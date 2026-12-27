"""Audio DSP helpers for poco-hub: far-field STT AGC and FFT double-clap detection."""

from __future__ import annotations

import logging
import statistics

import numpy as np

log = logging.getLogger("poco-hub.dsp")

SAMPLE_RATE = 16000
FRAME_SAMPLES = 320  # 20 ms
FRAME_BYTES = FRAME_SAMPLES * 2
PRE_ROLL_FRAMES = 25  # 0.5 s

_HANN_WIN = np.hanning(FRAME_SAMPLES).astype(np.float32)
_FREQS = np.fft.rfftfreq(FRAME_SAMPLES, 1.0 / SAMPLE_RATE)
_BAND_ALL = (_FREQS >= 300.0) & (_FREQS <= 7500.0)
_BAND_LOW = (_FREQS >= 50.0) & (_FREQS < 400.0)
_BAND_MIDHIGH = (_FREQS >= 700.0) & (_FREQS <= 6500.0)
_BAND_FLAT = (_FREQS >= 500.0) & (_FREQS <= 6500.0)


def normalize_for_stt(frame: np.ndarray, ref_rms: float) -> np.ndarray:
    """Gentle automatic gain normalization for far-field speech before feeding Moonshine."""
    gain = min(5.0, max(1.0, 0.08 / max(ref_rms, 0.016)))
    if gain <= 1.02:
        return frame
    return np.clip(frame * gain, -0.95, 0.95).astype(np.float32)


class DoubleClapDetector:
    """Strict FFT spectral + temporal broadband double-clap classifier.

    Rejects whistles (narrowband tonality / low spectral flatness), speech (low flatness,
    sustained envelope), low-frequency desk thuds (low-band dominance), continuous loud
    noise, and 3+ impulse bursts (typing/rustling/applause) via a 240 ms burst-guard delay.

    Uses a room-reverb-tolerant inter-clap valley check (min + median RMS between clap 1
    and clap 2 onset) so realistic reverberant double-claps are reliably accepted.
    """

    def __init__(
        self,
        min_gap_s: float = 0.13,
        max_gap_s: float = 0.55,
        refractory_s: float = 1.2,
        burst_guard_s: float = 0.24,
    ) -> None:
        self.min_gap_s = min_gap_s
        self.max_gap_s = max_gap_s
        self.refractory_s = refractory_s
        self.burst_guard_s = burst_guard_s

        self.noise_rms = 0.005
        self.noise_peak = 0.012
        self._prev_rms = 0.005
        self._pending: dict[str, float] | None = None
        self._last_clap_t = 0.0
        self._last_clap_rms = 0.0
        self._last_clap_peak = 0.0
        self._inter_rms: list[float] = []
        self._fire_at: float | None = None
        self._refractory_until = 0.0
        self.last_impulse_t = 0.0

    def reset(self) -> None:
        self._pending = None
        self._fire_at = None
        self._last_clap_t = 0.0
        self._last_clap_rms = 0.0
        self._last_clap_peak = 0.0
        self._inter_rms.clear()
        self._prev_rms = self.noise_rms

    def _clear_pair(self) -> None:
        self._fire_at = None
        self._last_clap_t = 0.0
        self._last_clap_rms = 0.0
        self._last_clap_peak = 0.0
        self._inter_rms.clear()

    def _update_noise_floor(self, rms: float, peak: float) -> None:
        if rms < max(0.03, 3.0 * self.noise_rms):
            self.noise_rms = 0.992 * self.noise_rms + 0.008 * rms
            self.noise_peak = 0.992 * self.noise_peak + 0.008 * peak
            self.noise_rms = min(max(self.noise_rms, 0.002), 0.04)
            self.noise_peak = min(max(self.noise_peak, 0.006), 0.09)

    def feed(self, frame: np.ndarray, now: float) -> bool:
        """Process one 20ms float32 frame. Returns True when a double-clap completes."""
        rms = float(np.sqrt(np.mean(frame * frame)))
        peak = float(np.max(np.abs(frame)))
        prev_rms = self._prev_rms
        self._prev_rms = rms

        # Check pending double-clap burst-guard timer
        if self._fire_at is not None and now >= self._fire_at:
            self._clear_pair()
            self._refractory_until = now + self.refractory_s
            return True

        # Expire stale first clap
        if self._fire_at is None and self._last_clap_t > 0.0 and (now - self._last_clap_t) > (self.max_gap_s + 0.20):
            self._clear_pair()

        # Finish evaluating an in-flight impulse decay candidate (must decay within 110 ms)
        if self._pending is not None:
            dt = now - self._pending["t"]
            if rms <= 0.40 * self._pending["rms"] and dt <= 0.11:
                p = self._pending
                self._pending = None
                clap_t = p["t"]
                # 3rd impulse during burst-guard window -> cancel (typing/rustling/applause)
                if self._fire_at is not None:
                    log.info(
                        "Clap burst rejected (3rd impulse peak=%.2f rms=%.3f flat=%.2f top3=%.2f low=%.2f)",
                        p["peak"], p["rms"], p["flat"], p["top3"], p["low_r"],
                    )
                    self._clear_pair()
                    self._refractory_until = now + self.refractory_s
                    return False

                gap = clap_t - self._last_clap_t if self._last_clap_t > 0.0 else -1.0
                # Pre-burst poisoning fix: rapid crack/clatter (<min_gap_s) resets pair + cools down
                if 0.0 < gap < self.min_gap_s:
                    log.info(
                        "Clap pre-burst rejected (gap=%.2fs peak=%.2f rms=%.3f crest=%.2f)",
                        gap, p["peak"], p["rms"], p["crest"],
                    )
                    self._clear_pair()
                    self._refractory_until = now + 0.65
                    return False

                log.info(
                    "Clap impulse confirmed (peak=%.2f rms=%.3f crest=%.2f flat=%.2f top3=%.2f low=%.2f gap=%.2fs)",
                    p["peak"], p["rms"], p["crest"], p["flat"], p["top3"], p["low_r"], gap,
                )
                if self.min_gap_s <= gap <= self.max_gap_s and now >= self._refractory_until:
                    amp_ratio = p["peak"] / max(self._last_clap_peak, 1e-6)
                    amp_ok = 0.28 <= amp_ratio <= 3.5
                    min_rms = min(self._last_clap_rms, p["rms"])
                    max_rms = max(self._last_clap_rms, p["rms"])
                    avg_rms = (self._last_clap_rms + p["rms"]) / 2.0
                    energy_ok = avg_rms >= 0.115 and max_rms >= 0.125

                    inter = self._inter_rms
                    # Trim at most 1 leading frame for clap-1 reverb tail when plenty of samples exist
                    valley = inter[1:] if len(inter) >= 4 else inter
                    if len(valley) >= 2:
                        min_v = float(min(valley))
                        med_v = float(statistics.median(valley))
                        valley_ok = (min_v <= 0.35 * min_rms) and (med_v <= 0.62 * min_rms)
                    elif len(valley) == 1:
                        min_v = med_v = float(valley[0])
                        valley_ok = min_v <= 0.45 * min_rms
                    else:
                        min_v = med_v = -1.0
                        valley_ok = False

                    if amp_ok and energy_ok and valley_ok:
                        self._fire_at = now + self.burst_guard_s
                        self._inter_rms.clear()
                        return False
                    log.info(
                        "Clap pair rejected (gap=%.2fs amp_ratio=%.2f avg_rms=%.3f max_rms=%.3f min_v=%.3f med_v=%.3f min_rms=%.3f n=%d)",
                        gap, amp_ratio, avg_rms, max_rms, min_v, med_v, min_rms, len(valley),
                    )

                self._last_clap_t = clap_t
                self._last_clap_rms = p["rms"]
                self._last_clap_peak = p["peak"]
                self._inter_rms.clear()
                return False
            if dt > 0.13:
                # Energy stayed high -> speech/music/thud, not a crisp clap
                self._pending = None
            return False

        # Detect new sharp broadband impulse attack BEFORE appending to _inter_rms
        # so clap-2's onset frame never contaminates the inter-clap valley calculation.
        peak_thresh = max(0.40, 18.0 * self.noise_peak)
        rms_thresh = max(0.095, 10.0 * self.noise_rms)
        crest = peak / max(rms, 1e-6)
        if (
            now >= self._refractory_until
            and peak >= peak_thresh
            and rms >= rms_thresh
            and crest <= 4.9
            and rms >= 3.5 * max(prev_rms, self.noise_rms)
        ):
            spec = np.fft.rfft(frame * _HANN_WIN)
            power = (spec.real * spec.real + spec.imag * spec.imag) + 1e-12
            p_all = power[_BAND_ALL]
            sum_all = float(np.sum(p_all))
            top3_sum = float(np.max(p_all[:-2] + p_all[1:-1] + p_all[2:]))
            top3_ratio = top3_sum / (sum_all + 1e-12)
            p_flat = power[_BAND_FLAT]
            flat = float(np.exp(np.mean(np.log(p_flat))) / (np.mean(p_flat) + 1e-12))
            p_low = float(np.sum(power[_BAND_LOW]))
            p_midhigh = float(np.sum(power[_BAND_MIDHIGH]))
            denom = p_low + sum_all + 1e-12
            low_ratio = p_low / denom
            midhigh_ratio = p_midhigh / denom

            if top3_ratio <= 0.28 and flat >= 0.14 and low_ratio <= 0.30 and midhigh_ratio >= 0.65:
                self._pending = {
                    "t": now,
                    "rms": rms,
                    "peak": peak,
                    "crest": crest,
                    "flat": flat,
                    "top3": top3_ratio,
                    "low_r": low_ratio,
                }
                self.last_impulse_t = now
                return False

        # Track inter-clap RMS while waiting for second clap (onset frames excluded above)
        if self._fire_at is None and self._last_clap_t > 0.0:
            self._inter_rms.append(rms)

        self._update_noise_floor(rms, peak)
        return False
