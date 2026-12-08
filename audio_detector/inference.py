"""Lightweight siren detector (no ML model, just DSP).

Emergency sirens have a very recognisable acoustic signature that we can spot
with a plain FFT — no TensorFlow required:

  * A strong, *narrowband* tone (the siren pitch) that stands far above the rest
    of the spectrum  -> high "tonal ratio".
  * Most of that energy sits in the 400-2000 Hz band -> high "band energy ratio".
  * The pitch *moves* over time (wail sweeps up/down, yelp oscillates fast,
    hi-lo alternates between two tones) -> frequency "modulation".

Steady tones (a fan, a hum), speech and music fail at least one of these tests,
which keeps false positives down. We combine the three cues into a 0..1
confidence score and require it to hold for a few consecutive blocks before we
call it a siren.
"""

from __future__ import annotations

import collections
import logging
import math
from dataclasses import dataclass, field

import numpy as np

from .config import CONFIG

log = logging.getLogger("siren.infer")


@dataclass
class DetectionResult:
    is_siren: bool
    confidence: float
    peak_freq: float          # dominant frequency in the siren band (Hz)
    modulation_hz: float      # spread of the dominant pitch over the history
    rms: float                # loudness of the current block
    class_name: str = "emergency_siren"
    subtype: str = "unknown"  # best-effort guess: police / ambulance / fire


@dataclass
class _Frame:
    peak_freq: float
    tonal_ratio: float
    band_energy: float
    is_tonal: bool


class SirenDetector:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        # How many blocks fit in the history window.
        frames = max(1, int(round(cfg.history_seconds * cfg.sample_rate / cfg.block_size)))
        self._history: collections.deque[_Frame] = collections.deque(maxlen=frames)
        self._window = np.hanning(cfg.block_size).astype(np.float32)
        self._freqs = np.fft.rfftfreq(cfg.block_size, 1.0 / cfg.sample_rate)
        self._band = (self._freqs >= cfg.siren_low_hz) & (self._freqs <= cfg.siren_high_hz)
        self._band_freqs = self._freqs[self._band]

    # -- per-block analysis ------------------------------------------------
    def _analyse_block(self, block: np.ndarray) -> _Frame:
        n = self.cfg.block_size
        if len(block) < n:
            block = np.pad(block, (0, n - len(block)))
        elif len(block) > n:
            block = block[:n]

        rms = float(np.sqrt(np.mean(block * block)) + 1e-12)

        spectrum = np.abs(np.fft.rfft(block * self._window))
        band = spectrum[self._band]
        if band.size == 0 or rms < self.cfg.silence_rms:
            return _Frame(0.0, 0.0, 0.0, is_tonal=False)

        peak_idx = int(np.argmax(band))
        peak_freq = float(self._band_freqs[peak_idx])
        peak_mag = float(band[peak_idx])

        # Peak height relative to the spectrum's NOISE FLOOR (median), not the
        # band mean. This is an SNR-like measure that stays meaningful when the
        # room is noisy and the siren has harmonics — a real siren tone still
        # towers over the noise floor.
        noise_floor = float(np.median(spectrum)) + 1e-9
        tonal_ratio = peak_mag / noise_floor
        band_energy = float(np.sum(band)) / (float(np.sum(spectrum)) + 1e-9)

        # Optional pitch lock: only accept peaks near the configured centre freq.
        in_window = (
            self.cfg.peak_center_hz <= 0
            or abs(peak_freq - self.cfg.peak_center_hz) <= self.cfg.peak_tolerance_hz
        )

        is_tonal = (
            rms >= self.cfg.silence_rms
            and tonal_ratio >= self.cfg.tonal_ratio_min
            and band_energy >= self.cfg.band_energy_min
            and in_window
        )
        return _Frame(peak_freq, tonal_ratio, band_energy, is_tonal)

    # -- classification over the history window ---------------------------
    def _guess_subtype(self, freqs: np.ndarray, modulation: float) -> str:
        """Very rough guess of siren type from the pitch behaviour.

        This is heuristic and not authoritative — the traffic-light action is the
        same for any emergency siren; the subtype is only extra metadata.
        """
        if freqs.size < 3:
            return "unknown"
        # Count direction changes in the pitch track -> how "jumpy" it is.
        diffs = np.diff(freqs)
        sign_changes = int(np.sum(np.abs(np.diff(np.sign(diffs))) > 0))
        if modulation < 120:
            return "fire_engine"      # near two-tone / narrow hi-lo
        if sign_changes >= max(2, freqs.size // 3):
            return "police_siren"     # fast oscillating yelp
        return "ambulance_siren"      # slower, wide wail

    def process(self, block: np.ndarray) -> DetectionResult:
        frame = self._analyse_block(block)
        self._history.append(frame)

        tonal_frames = [f for f in self._history if f.is_tonal]
        # Not enough evidence yet.
        if len(tonal_frames) < self.cfg.raise_frames:
            return DetectionResult(
                is_siren=False, confidence=0.0,
                peak_freq=frame.peak_freq, modulation_hz=0.0, rms=0.0,
            )

        freqs = np.array([f.peak_freq for f in tonal_frames], dtype=np.float32)
        modulation = float(np.max(freqs) - np.min(freqs))
        avg_tonal = float(np.mean([f.tonal_ratio for f in tonal_frames]))
        avg_band = float(np.mean([f.band_energy for f in tonal_frames]))

        # Normalise each cue to roughly 0..1 and blend.
        tonal_norm = min(avg_tonal / (self.cfg.tonal_ratio_min * 2.5), 1.0)
        band_norm = min(avg_band / max(self.cfg.band_energy_min * 2.0, 1e-6), 1.0)
        mod_norm = min(modulation / 300.0, 1.0)
        confidence = 0.45 * tonal_norm + 0.25 * band_norm + 0.30 * mod_norm

        # If a pitch lock is set, the peak-frequency window (applied per frame in
        # _analyse_block) is the discriminator, so modulation isn't required — a
        # steady tone at the target pitch should still count. Otherwise a siren
        # must MODULATE, which rejects steady tones (a hum, a single held note).
        # Broadband noise and speech are already rejected upstream because their
        # peak never towers over the noise floor (low tonal_ratio).
        if self.cfg.peak_center_hz > 0:
            is_siren = bool(confidence >= self.cfg.confidence_threshold)
        else:
            modulates = modulation >= self.cfg.min_modulation_hz
            is_siren = bool(confidence >= self.cfg.confidence_threshold and modulates)

        subtype = self._guess_subtype(freqs, modulation) if is_siren else "unknown"
        return DetectionResult(
            is_siren=is_siren,
            confidence=round(confidence, 3),
            peak_freq=round(float(np.mean(freqs)), 1),
            modulation_hz=round(modulation, 1),
            rms=round(float(math.sqrt(np.mean(block * block)) if block.size else 0.0), 4),
            subtype=subtype,
        )


def build_detector(cfg: Config = CONFIG):
    """Create the configured detector.

    Returns a YAMNet detector when ``engine="yamnet"`` and TensorFlow is
    available; otherwise falls back to the lightweight FFT detector so the app
    always runs. Both expose the same ``process(block) -> DetectionResult``.
    """
    if cfg.engine.lower() == "yamnet":
        try:
            from .yamnet_detector import YamnetDetector
            return YamnetDetector(cfg)
        except Exception as e:  # noqa: BLE001 - missing TF, download failure, etc.
            log.warning("YAMNet unavailable (%s) — falling back to the FFT detector", e)
    return SirenDetector(cfg)
