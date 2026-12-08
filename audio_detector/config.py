"""Central configuration for the emergency siren detector.

Everything tunable lives here so the rest of the code stays clean. Values can be
overridden with environment variables (prefix ``SIREN_``) for quick experiments,
e.g. ``SIREN_CONFIDENCE_THRESHOLD=0.7``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _envf(name: str, default: float) -> float:
    try:
        return float(os.environ[f"SIREN_{name}"])
    except (KeyError, ValueError):
        return default


def _envi(name: str, default: int) -> int:
    try:
        return int(os.environ[f"SIREN_{name}"])
    except (KeyError, ValueError):
        return default


def _envs(name: str, default: str) -> str:
    return os.environ.get(f"SIREN_{name}", default)


def _envb(name: str, default: bool) -> bool:
    val = os.environ.get(f"SIREN_{name}")
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # ---- Serial / Arduino ------------------------------------------------
    baud_rate: int = _envi("BAUD_RATE", 9600)
    serial_timeout: float = _envf("SERIAL_TIMEOUT", 1.0)
    reconnect_seconds: float = _envf("RECONNECT_SECONDS", 3.0)
    emergency_cmd: bytes = b"E"   # force the traffic lane open
    clear_cmd: bytes = b"C"       # release the lane back to normal

    # ---- Audio capture ---------------------------------------------------
    sample_rate: int = _envi("SAMPLE_RATE", 16000)
    block_size: int = _envi("BLOCK_SIZE", 2048)   # samples per block (~0.13s @ 16k)
    input_device: int | None = None               # None = system default mic
    history_seconds: float = _envf("HISTORY_SECONDS", 2.5)

    # ---- Detection engine ------------------------------------------------
    # "yamnet" = accurate ML classifier (needs TensorFlow); "fft" = lightweight
    # DSP heuristic (NumPy only). YAMNet falls back to FFT if TF is unavailable.
    engine: str = _envs("ENGINE", "yamnet")

    # ---- YAMNet settings -------------------------------------------------
    yamnet_model_url: str = _envs("YAMNET_URL", "https://tfhub.dev/google/yamnet/1")
    yamnet_threshold: float = _envf("YAMNET_THRESHOLD", 0.30)     # siren-class score
    yamnet_window_seconds: float = _envf("YAMNET_WINDOW", 0.96)   # audio fed per run
    yamnet_stride_seconds: float = _envf("YAMNET_STRIDE", 0.30)   # re-run interval

    # ---- Siren detection (lightweight FFT heuristic) ---------------------
    siren_low_hz: float = _envf("SIREN_LOW_HZ", 400.0)
    siren_high_hz: float = _envf("SIREN_HIGH_HZ", 2000.0)
    # Lock detection to a specific siren pitch: only fire when the dominant peak
    # is within +/- peak_tolerance_hz of peak_center_hz. Set peak_center_hz = 0
    # to disable and detect any modulating tone in the band.
    peak_center_hz: float = _envf("PEAK_CENTER_HZ", 820.0)
    peak_tolerance_hz: float = _envf("PEAK_TOLERANCE_HZ", 60.0)
    silence_rms: float = _envf("SILENCE_RMS", 0.005)   # below this = no signal
    # tonal_ratio_min: dominant peak height vs the spectrum's noise floor (SNR-ish).
    tonal_ratio_min: float = _envf("TONAL_RATIO_MIN", 6.0)
    band_energy_min: float = _envf("BAND_ENERGY_MIN", 0.20)
    min_modulation_hz: float = _envf("MIN_MODULATION_HZ", 30.0)
    confidence_threshold: float = _envf("CONFIDENCE_THRESHOLD", 0.50)
    raise_frames: int = _envi("RAISE_FRAMES", 3)       # sustained frames to trigger
    clear_seconds: float = _envf("CLEAR_SECONDS", 2.0)  # silence before releasing

    # ---- Backend (optional, disabled by default) -------------------------
    backend_enabled: bool = _envb("BACKEND_ENABLED", False)
    api_url: str = _envs("API_URL", "http://localhost:8000/api/events")
    api_key: str = _envs("API_KEY", "")
    device_id: str = _envs("DEVICE_ID", "traffic-node-01")

    # ---- Logging ---------------------------------------------------------
    log_level: str = _envs("LOG_LEVEL", "INFO")


CONFIG = Config()
