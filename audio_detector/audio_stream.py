"""Microphone capture.

Uses ``sounddevice`` to pull mono audio blocks from the default (or configured)
input device and hand them to the detector one block at a time. The stream runs
on its own thread inside sounddevice; we bridge to the main loop with a queue.
"""

from __future__ import annotations

import logging
import queue

import numpy as np
import sounddevice as sd

from .config import CONFIG

log = logging.getLogger("siren.audio")


def list_input_devices():
    """Return [(index, name, max_input_channels)] for available input devices."""
    devices = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devices.append((i, d["name"], d["max_input_channels"]))
    return devices


class AudioStream:
    """Blocking iterator over mono float32 audio blocks from the microphone."""

    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=32)
        self._stream: sd.InputStream | None = None

    def _callback(self, indata, frames, time_info, status):  # noqa: ARG002
        if status:
            log.debug("audio status: %s", status)
        # Copy to mono float32; drop the block if we're falling behind rather
        # than blocking the audio thread.
        mono = indata[:, 0].astype(np.float32, copy=True)
        try:
            self._queue.put_nowait(mono)
        except queue.Full:
            log.debug("audio queue full — dropping a block")

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.cfg.sample_rate,
            blocksize=self.cfg.block_size,
            channels=1,
            dtype="float32",
            device=self.cfg.input_device,
            callback=self._callback,
        )
        self._stream.start()
        dev = self.cfg.input_device if self.cfg.input_device is not None else "default"
        log.info(
            "Microphone open (device=%s, %d Hz, block=%d samples)",
            dev, self.cfg.sample_rate, self.cfg.block_size,
        )

    def blocks(self, poll_timeout: float = 0.5):
        """Yield audio blocks forever (until the stream is stopped)."""
        while True:
            try:
                yield self._queue.get(timeout=poll_timeout)
            except queue.Empty:
                continue

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except sd.PortAudioError as e:
                log.debug("error closing audio stream: %s", e)
            self._stream = None
