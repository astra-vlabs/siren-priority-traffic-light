"""Main entry point for the emergency siren detector.

Flow (matches the project brief):
  1. Print the system's COM ports and let the operator select the traffic-light
     port.
  2. Connect to the Arduino over that port.
  3. Open the microphone and start real-time siren detection.
  4. On a confident siren detection -> force the traffic lane OPEN (send 'E').
     When the siren has been gone for a few seconds -> release it (send 'C').

Run with:  python -m audio_detector.detector
"""

from __future__ import annotations

import datetime
import logging
import sys
import time

from .api_client import EventClient, build_event
from .audio_stream import AudioStream
from .config import CONFIG
from .inference import build_detector
from .serial_controller import ArduinoController, select_port_interactive


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)-12s %(message)s",
        datefmt="%H:%M:%S",
    )


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def run() -> int:
    cfg = CONFIG
    _setup_logging(cfg.log_level)
    log = logging.getLogger("siren.main")

    print("=" * 60)
    print("  Emergency Siren Detector  ->  Traffic-Light Priority")
    print("=" * 60)

    # --- 1. choose the COM port ------------------------------------------
    port = select_port_interactive()
    if not port:
        print("No port selected. Exiting.")
        return 1

    # --- 2. connect to the Arduino ---------------------------------------
    arduino = ArduinoController(port, cfg)
    if not arduino.connect():
        print(f"Could not connect to {port}. Check the cable and try again.")
        return 1

    # --- 3. start the microphone + detector ------------------------------
    log.info("Detection engine: %s", cfg.engine)
    detector = build_detector(cfg)
    events = EventClient(cfg)
    stream = AudioStream(cfg)

    try:
        stream.start()
    except Exception as e:  # noqa: BLE001
        log.error("Could not open microphone: %s", e)
        arduino.close()
        return 1

    print("\nListening for sirens... (press Ctrl+C to stop)\n")

    last_siren_time = 0.0
    try:
        for block in stream.blocks():
            result = detector.process(block)
            now = time.monotonic()

            if result.is_siren:
                last_siren_time = now
                if not arduino.emergency_active:
                    log.info(
                        "SIREN detected: %s conf=%.2f peak=%.0fHz mod=%.0fHz",
                        result.subtype, result.confidence,
                        result.peak_freq, result.modulation_hz,
                    )
                    arduino.raise_emergency()
                    events.send(build_event(result, cfg, _now_iso()))

            # Release the lane once the siren has been quiet long enough.
            elif arduino.emergency_active and (now - last_siren_time) >= cfg.clear_seconds:
                arduino.clear_emergency()

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stream.stop()
        arduino.close()

    return 0


if __name__ == "__main__":
    sys.exit(run())
