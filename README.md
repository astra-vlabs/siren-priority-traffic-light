# Siren-Priority Traffic Light

A two-road IR-sensed traffic light (Arduino) and a Python service that listens to a microphone. When the
service detects an emergency siren (police, ambulance or fire), it forces the light **green** for the
emergency vehicle, then returns the intersection to normal once the siren has stopped.

```
microphone ─► audio_stream ─► detector engine (YAMNet | FFT) ─► detector ─► serial_controller ──'E' / 'C'──► Arduino
```

## Components

### Arduino traffic controller (`single/single.ino`)

Each road has its own IR vehicle sensor and green/yellow/red LEDs, plus a shared buzzer. Normal operation
is a finite-state machine:

| Situation | Result |
|---|---|
| No vehicle on either road | Both RED |
| Vehicle on one road only | That road GREEN (held while the vehicle stays), the other RED |
| Vehicles on both roads | GREEN alternates every 5 s |
| One road empties during alternation | The busy road stays GREEN and alternation stops |

Every GREEN→RED change goes through a yellow phase. Both IR sensors are active-LOW.

Serial protocol (9600 baud, one character per command):

| Command | Action | Reply |
|---|---|---|
| `E` or `1` | Emergency on road 1: force GREEN, hold the other road RED | `ACK:E1` |
| `2` | Emergency on road 2 | `ACK:E2` |
| `C` | Clear the emergency and resume normal operation | `ACK:C` |
| `S` | Status query | `MODE:...` |

| Pin | Road 1 | Road 2 |
|---|---|---|
| IR sensor | D8 | D9 |
| Green / Yellow / Red | D2 / D3 / D4 | D5 / D6 / D7 |
| Buzzer | D12 (shared) | |

### Siren detector (`audio_detector/`)

Two detection engines, selected with `SIREN_ENGINE`:

- **`yamnet`** (default): Google's YAMNet AudioSet classifier from TensorFlow Hub (about a 17 MB download
  on first run). It watches the siren-related classes (police car, ambulance, fire engine, siren, civil
  defence, emergency vehicle). If TensorFlow is not installed, it falls back to `fft` automatically.
- **`fft`**: a lightweight NumPy heuristic with no TensorFlow. It looks for a strong narrowband tone in the
  400–2000 Hz band whose pitch modulates over time.

A siren must be detected over several consecutive frames before `E` is sent. `C` is sent after the siren
has been quiet for `clear_seconds` (default 2 s). The serial link reconnects automatically. Events can
optionally be posted to an HTTP backend.

| Module | Role |
|---|---|
| `detector.py` | Entry point: COM-port selection, detection loop, emergency/clear decisions |
| `audio_stream.py` | Microphone capture (sounddevice) |
| `yamnet_detector.py`, `inference.py` | YAMNet and FFT engines |
| `serial_controller.py` | Serial link to the Arduino, with reconnect |
| `api_client.py` | Optional event reporting |
| `monitor.py` | Live detection meter for tuning (no Arduino needed) |
| `config.py` | All settings, overridable with `SIREN_*` environment variables |

## Installation

1. Upload `single/single.ino` to an Arduino Uno with the Arduino IDE (no extra libraries).
2. Install the Python dependencies:

   ```bash
   pip install -r audio_detector/requirements.txt
   ```

   To run without TensorFlow, skip the `tensorflow` / `tensorflow_hub` lines and use `SIREN_ENGINE=fft`.

## Running

From this project folder:

```bash
python -m audio_detector.detector
```

The detector lists the COM ports and asks you to pick the Arduino's. It then opens the microphone and
starts listening. Press `Ctrl+C` to stop.

Test detection without the Arduino:

```bash
python -m audio_detector.monitor
```

The meter shows the RMS level and engine-specific values (YAMNet: class and confidence; FFT: peak
frequency, tonal ratio, band energy, modulation and confidence), and marks `<-- SIREN` when the threshold
is reached.

## Configuration

Examples (PowerShell: `$env:SIREN_ENGINE="fft"`):

```bash
SIREN_YAMNET_THRESHOLD=0.2 python -m audio_detector.detector    # more sensitive YAMNet (default 0.30)
SIREN_ENGINE=fft python -m audio_detector.detector              # lightweight engine
```

Key settings: `BAUD_RATE` (9600), `SAMPLE_RATE` (16000), `YAMNET_THRESHOLD`, `CONFIDENCE_THRESHOLD`,
`TONAL_RATIO_MIN`, `MIN_MODULATION_HZ`, `SIREN_LOW_HZ` / `SIREN_HIGH_HZ`, `RAISE_FRAMES`, `CLEAR_SECONDS`.
For event reporting, set `BACKEND_ENABLED=true`, `API_URL`, `API_KEY` and `DEVICE_ID`. Every setting is
prefixed with `SIREN_` when set as an environment variable.

Tuning tips: if real sirens are missed, lower the YAMNet threshold (or the FFT `TONAL_RATIO_MIN` /
`CONFIDENCE_THRESHOLD`). If background noise triggers it, raise them.
