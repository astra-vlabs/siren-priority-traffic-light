"""YAMNet-based siren detector.

Uses Google's YAMNet (via TensorFlow Hub) to classify microphone audio into 521
AudioSet classes and watches the emergency-siren ones:

    Emergency vehicle, Police car (siren), Ambulance (siren),
    Fire engine/fire truck (siren), Siren, Civil defense siren

This is far more robust on real-world audio than the FFT heuristic. It is heavier
(needs TensorFlow + a one-time ~17MB model download) but shares the exact same
``DetectionResult`` interface, so the rest of the app is unchanged.

YAMNet expects **16 kHz mono float32** audio; keep ``sample_rate = 16000``.
"""

from __future__ import annotations

import csv
import io
import logging

import numpy as np

from .config import CONFIG
from .inference import DetectionResult

log = logging.getLogger("siren.yamnet")

# Map YAMNet class display-names -> our subtype labels.
_SUBTYPE_BY_NAME = {
    "police car (siren)": "police_siren",
    "ambulance (siren)": "ambulance_siren",
    "fire engine, fire truck (siren)": "fire_engine",
    "civil defense siren": "civil_defense_siren",
    "emergency vehicle": "emergency_vehicle",
    "siren": "siren",
}


class YamnetDetector:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        if cfg.sample_rate != 16000:
            log.warning("YAMNet expects 16 kHz audio; sample_rate=%d may hurt accuracy",
                        cfg.sample_rate)

        # Import TF lazily so the FFT engine works without TensorFlow installed.
        import tensorflow_hub as hub  # noqa: F401

        log.info("Loading YAMNet model (first run downloads ~17MB) ...")
        self._model = hub.load(cfg.yamnet_model_url)

        # Read the class map and locate the siren-related classes.
        class_map_path = self._model.class_map_path().numpy().decode("utf-8")
        with io.open(class_map_path) as f:
            self._names = [row["display_name"] for row in csv.DictReader(f)]

        self._siren_idx: dict[int, str] = {}
        for i, name in enumerate(self._names):
            key = name.lower()
            if "siren" in key or "emergency vehicle" in key:
                self._siren_idx[i] = _SUBTYPE_BY_NAME.get(key, "siren")
        log.info("YAMNet ready — watching %d siren classes: %s",
                 len(self._siren_idx),
                 ", ".join(self._names[i] for i in self._siren_idx))

        # Rolling audio buffer. YAMNet needs ~0.975 s for one frame; we keep a
        # ~1 s window and re-run inference every ``stride`` samples to bound CPU.
        self._window = int(cfg.yamnet_window_seconds * cfg.sample_rate)
        self._min_samples = 15600  # YAMNet's minimum for a single output frame
        self._stride = max(1, int(cfg.yamnet_stride_seconds * cfg.sample_rate))
        self._buffer = np.zeros(0, dtype=np.float32)
        self._since_infer = 0
        self._last = DetectionResult(False, 0.0, 0.0, 0.0, 0.0)

    def process(self, block: np.ndarray) -> DetectionResult:
        # Append the new block and keep only the most recent window.
        self._buffer = np.concatenate([self._buffer, block.astype(np.float32)])
        if len(self._buffer) > self._window:
            self._buffer = self._buffer[-self._window:]
        self._since_infer += len(block)

        # Not enough audio yet, or not time to run inference again -> reuse last.
        if len(self._buffer) < self._min_samples or self._since_infer < self._stride:
            return self._last
        self._since_infer = 0

        # Run YAMNet. scores: (num_frames, 521); average over the window.
        scores, _emb, _spec = self._model(self._buffer)
        mean_scores = np.asarray(scores).mean(axis=0)

        # Best siren class and its score.
        best_i = max(self._siren_idx, key=lambda i: mean_scores[i])
        confidence = float(mean_scores[best_i])
        subtype = self._siren_idx[best_i] if confidence >= self.cfg.yamnet_threshold else "unknown"
        rms = float(np.sqrt(np.mean(self._buffer[-block.size:] ** 2))) if block.size else 0.0

        self._last = DetectionResult(
            is_siren=confidence >= self.cfg.yamnet_threshold,
            confidence=round(confidence, 3),
            peak_freq=0.0,        # not meaningful for a classifier
            modulation_hz=0.0,
            rms=round(rms, 4),
            subtype=subtype,
        )
        return self._last
