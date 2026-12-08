"""Live audio meter for tuning the siren detector.

Run this WITHOUT the Arduino to see exactly what the microphone hears while you
play a siren. It prints the numbers the detector uses so you can pick good
thresholds for your room/mic:

    python -m audio_detector.monitor

Columns:
  rms        loudness of the block (below silence_rms = ignored)
  peakHz     dominant frequency in the 400-2000 Hz siren band
  tonal      how narrowband the peak is (tonal_ratio_min to trigger)
  band%      fraction of energy inside the siren band (band_energy_min)
  modHz      how much the pitch has moved recently (min_modulation_hz)
  conf       combined confidence (confidence_threshold to fire)
  <-- SIREN  appears when it would trigger the light
"""

from __future__ import annotations

import numpy as np

from .audio_stream import AudioStream
from .config import CONFIG
from .inference import SirenDetector, build_detector


def run() -> int:
    cfg = CONFIG
    det = build_detector(cfg)
    is_fft = isinstance(det, SirenDetector)
    stream = AudioStream(cfg)

    print(f"Live siren meter [engine={cfg.engine}] — play a siren near the mic. "
          "Ctrl+C to stop.\n")
    if is_fft:
        print("Thresholds:  tonal>=%.1f  band>=%.2f  mod>=%.0fHz  conf>=%.2f"
              % (cfg.tonal_ratio_min, cfg.band_energy_min,
                 cfg.min_modulation_hz, cfg.confidence_threshold))
        if cfg.peak_center_hz > 0:
            print("Pitch lock:  peak must be %.0f +/- %.0f Hz"
                  % (cfg.peak_center_hz, cfg.peak_tolerance_hz))
        print()
        print(f"{'rms':>7} {'peakHz':>7} {'tonal':>7} {'band%':>6} {'modHz':>6} {'conf':>5}")
    else:
        print("YAMNet siren-class score (fires at conf>=%.2f):\n" % cfg.yamnet_threshold)
        print(f"{'rms':>7} {'conf':>6} {'class':>20}")

    try:
        for block in stream.blocks():
            res = det.process(block)
            flag = "  <-- SIREN" if res.is_siren else ""

            if is_fft:
                # Re-derive the raw FFT cues for display.
                n = cfg.block_size
                b = block[:n] if len(block) >= n else np.pad(block, (0, n - len(block)))
                rms = float(np.sqrt(np.mean(b * b)))
                spec = np.abs(np.fft.rfft(b * np.hanning(n)))
                freqs = np.fft.rfftfreq(n, 1.0 / cfg.sample_rate)
                mask = (freqs >= cfg.siren_low_hz) & (freqs <= cfg.siren_high_hz)
                band = spec[mask]
                if band.size:
                    pk = int(np.argmax(band))
                    peak_hz = float(freqs[mask][pk])
                    tonal = float(band[pk]) / (float(np.median(spec)) + 1e-9)
                    band_pct = float(np.sum(band)) / (float(np.sum(spec)) + 1e-9)
                else:
                    peak_hz = tonal = band_pct = 0.0
                print(f"{rms:7.4f} {peak_hz:7.0f} {tonal:7.1f} {band_pct*100:6.1f} "
                      f"{res.modulation_hz:6.0f} {res.confidence:5.2f}{flag}")
            else:
                print(f"{res.rms:7.4f} {res.confidence:6.2f} {res.subtype:>20}{flag}")
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        stream.stop()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(run())
