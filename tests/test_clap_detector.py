"""Unit tests for DoubleClapDetector (synthetic + real room journal profiles)."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from audio_dsp import FRAME_SAMPLES, SAMPLE_RATE, DoubleClapDetector


def _make_clap_frame(rng: np.random.Generator, scale: float = 0.6, min_rms_ratio: float = 0.0) -> np.ndarray:
    x = rng.normal(0.0, 1.0, FRAME_SAMPLES).astype(np.float32)
    # Shape into a realistic broadband hand-clap spectrum (700 Hz - 6 kHz)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(FRAME_SAMPLES, 1.0 / SAMPLE_RATE)
    spec[(freqs < 650.0) | (freqs > 6200.0)] = 0.0
    x = np.fft.irfft(spec, n=FRAME_SAMPLES).astype(np.float32)
    x = x / max(float(np.max(np.abs(x))), 1e-6) * scale
    if min_rms_ratio > 0.0:
        x = np.clip(x * 1.8, -scale, scale).astype(np.float32)
    return x


def _run_frames(detector: DoubleClapDetector, frames: list[np.ndarray], start_t: float = 10.0) -> int:
    hits = 0
    t = start_t
    for f in frames:
        if detector.feed(f, t):
            hits += 1
        t += 0.02
    return hits


def _place_signal(
    buf: np.ndarray,
    offset_frames: int,
    signal_frames: list[np.ndarray],
) -> None:
    for i, f in enumerate(signal_frames):
        idx = offset_frames + i
        if 0 <= idx < len(buf):
            buf[idx] = f


class TestDoubleClapDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)

    def _silence(self, n_frames: int, amp: float = 0.002) -> list[np.ndarray]:
        return [self.rng.normal(0.0, amp, FRAME_SAMPLES).astype(np.float32) for _ in range(n_frames)]

    def _double_clap_stream(
        self,
        gap_frames: int,
        reverb_tail: list[float] | None = None,
        clap_scales: tuple[float, float] = (0.62, 0.65),
    ) -> list[np.ndarray]:
        frames = self._silence(90)
        c1 = _make_clap_frame(self.rng, clap_scales[0])
        c2 = _make_clap_frame(self.rng, clap_scales[1])
        pos1 = 15
        pos2 = pos1 + gap_frames
        _place_signal(frames, pos1, [c1])
        if reverb_tail:
            for j, target_rms in enumerate(reverb_tail):
                idx = pos1 + 1 + j
                if idx < pos2:
                    n = self.rng.normal(0.0, 1.0, FRAME_SAMPLES).astype(np.float32)
                    n = n / max(float(np.sqrt(np.mean(n * n))), 1e-6) * target_rms
                    frames[idx] = n
        _place_signal(frames, pos2, [c2])
        # Tail decay after clap 2
        tail2 = self.rng.normal(0.0, 0.015, FRAME_SAMPLES).astype(np.float32)
        _place_signal(frames, pos2 + 1, [tail2])
        return frames

    def test_quiet_ambient_rejected(self) -> None:
        det = DoubleClapDetector()
        self.assertEqual(_run_frames(det, self._silence(100, amp=0.004)), 0)

    def test_speech_like_sustained_rejected(self) -> None:
        det = DoubleClapDetector()
        frames = self._silence(100)
        t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        for i in range(15, 35):
            # Voiced harmonics + slight envelope
            frames[i] = 0.18 * (np.sin(2 * np.pi * 180 * t) + 0.5 * np.sin(2 * np.pi * 360 * t))
        self.assertEqual(_run_frames(det, frames), 0)

    def test_low_freq_double_desk_thud_rejected(self) -> None:
        det = DoubleClapDetector()
        frames = self._silence(90)
        t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        thud = (0.65 * np.sin(2 * np.pi * 80 * t)).astype(np.float32)
        _place_signal(frames, 15, [thud])
        _place_signal(frames, 27, [thud])
        self.assertEqual(_run_frames(det, frames), 0)

    def test_double_whistle_2200hz_rejected(self) -> None:
        det = DoubleClapDetector()
        frames = self._silence(90)
        t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        w = (0.55 * np.sin(2 * np.pi * 2200 * t)).astype(np.float32)
        _place_signal(frames, 15, [w])
        _place_signal(frames, 28, [w])
        self.assertEqual(_run_frames(det, frames), 0)

    def test_dual_tone_whistle_rejected(self) -> None:
        det = DoubleClapDetector()
        frames = self._silence(90)
        t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        w = (0.35 * np.sin(2 * np.pi * 1600 * t) + 0.35 * np.sin(2 * np.pi * 3200 * t)).astype(np.float32)
        _place_signal(frames, 15, [w])
        _place_signal(frames, 28, [w])
        self.assertEqual(_run_frames(det, frames), 0)

    def test_triple_impulse_burst_rejected(self) -> None:
        det = DoubleClapDetector()
        frames = self._silence(100)
        _place_signal(frames, 15, [_make_clap_frame(self.rng, 0.6)])
        _place_signal(frames, 26, [_make_clap_frame(self.rng, 0.6)])
        _place_signal(frames, 36, [_make_clap_frame(self.rng, 0.6)])
        self.assertEqual(_run_frames(det, frames), 0)

    def test_continuous_loud_noise_between_claps_rejected(self) -> None:
        det = DoubleClapDetector()
        # High sustained level between clap 1 and clap 2 -> no quiet valley
        frames = self._double_clap_stream(gap_frames=12, reverb_tail=[0.09] * 11, clap_scales=(0.55, 0.58))
        self.assertEqual(_run_frames(det, frames), 0)

    def test_clean_broadband_double_clap_accepted(self) -> None:
        det = DoubleClapDetector()
        frames = self._double_clap_stream(gap_frames=14)
        self.assertEqual(_run_frames(det, frames), 1)

    def test_fast_double_clap_160ms_accepted(self) -> None:
        # Matches journal 21:09:44 (gap=0.16s, peak=0.41 / 0.71)
        det = DoubleClapDetector()
        frames = self._double_clap_stream(
            gap_frames=8,
            reverb_tail=[0.032, 0.020, 0.015, 0.012, 0.010, 0.009, 0.008],
            clap_scales=(0.45, 0.71),
        )
        self.assertEqual(_run_frames(det, frames), 1)

    def test_reverb_double_clap_200ms_accepted(self) -> None:
        # Matches journal 20:50:52 (gap=0.20s, amp_ratio=1.18, reverb tail)
        det = DoubleClapDetector()
        frames = self._double_clap_stream(
            gap_frames=10,
            reverb_tail=[0.048, 0.046, 0.044, 0.042, 0.040, 0.039, 0.038, 0.035, 0.032],
            clap_scales=(0.54, 0.64),
        )
        self.assertEqual(_run_frames(det, frames), 1)

    def test_reverb_double_clap_230ms_accepted(self) -> None:
        # Matches journal 20:50:53 (gap=0.23s, louder clap 1 + room reverb decaying into clap 2)
        det = DoubleClapDetector()
        frames = self._double_clap_stream(
            gap_frames=11,
            reverb_tail=[0.095, 0.090, 0.088, 0.085, 0.080, 0.075, 0.070, 0.064, 0.060, 0.055],
            clap_scales=(0.65, 0.67),
        )
        # Boost clap-1 RMS slightly to match real logged room clap (peak=0.65, rms~0.32)
        c1 = _make_clap_frame(self.rng, 0.65, min_rms_ratio=0.45)
        frames[15] = c1
        self.assertEqual(_run_frames(det, frames), 1)

    def _make_knuckle_crack(self, peak: float = 0.58) -> np.ndarray:
        # Brief 1.5 ms needle spike in broadband noise -> high crest factor (~6-9), low RMS (~0.065-0.09)
        f = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        spike = self.rng.normal(0.0, 1.0, 24).astype(np.float32)
        spike = spike / max(float(np.max(np.abs(spike))), 1e-6) * peak
        f[100:124] = spike
        return f

    def test_double_knuckle_crack_rejected(self) -> None:
        det = DoubleClapDetector()
        frames = self._silence(90)
        _place_signal(frames, 15, [self._make_knuckle_crack(0.58)])
        _place_signal(frames, 26, [self._make_knuckle_crack(0.62)])
        self.assertEqual(_run_frames(det, frames), 0)

    def test_pre_burst_triple_crack_rejected(self) -> None:
        # Mimics journal 13:46:56 (0.08s pre-crack followed by 0.22s pair)
        det = DoubleClapDetector()
        frames = self._silence(100)
        _place_signal(frames, 15, [_make_clap_frame(self.rng, 0.45)])
        _place_signal(frames, 19, [_make_clap_frame(self.rng, 0.46)])  # 0.08s gap -> pre-burst
        _place_signal(frames, 30, [_make_clap_frame(self.rng, 0.55)])  # 0.22s later
        self.assertEqual(_run_frames(det, frames), 0)


if __name__ == "__main__":
    unittest.main()
