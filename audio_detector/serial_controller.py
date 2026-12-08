"""Serial link to the Arduino traffic-light controller.

Two responsibilities:
  1. Enumerate the system's COM ports and let the user pick one (the first thing
     the program does on startup).
  2. Send the EMERGENCY / CLEAR commands and auto-reconnect if the cable drops.
"""

from __future__ import annotations

import logging
import time

import serial
from serial.tools import list_ports

from .config import CONFIG

log = logging.getLogger("siren.serial")


def list_serial_ports():
    """Return a list of (device, description) for every COM port on the system."""
    return [(p.device, p.description) for p in list_ports.comports()]


def select_port_interactive() -> str | None:
    """Print all COM ports and ask the user to choose one.

    Returns the chosen device string (e.g. ``"COM3"``), or ``None`` if the user
    aborts. This is the first interaction the program has with the operator.
    """
    ports = list_serial_ports()

    print("\n=== Available serial (COM) ports ===")
    if not ports:
        print("  (none found — plug in the Arduino and try again)")
        # Allow manual entry in case the OS is slow to enumerate.
        manual = input("Enter a port name manually (or press Enter to quit): ").strip()
        return manual or None

    for i, (device, desc) in enumerate(ports, start=1):
        print(f"  [{i}] {device:<8} {desc}")
    print("  [0] Quit")

    while True:
        choice = input(f"\nSelect the traffic-light port [1-{len(ports)}]: ").strip()
        if choice == "0":
            return None
        # Allow typing the port name directly too.
        for device, _ in ports:
            if choice.lower() == device.lower():
                return device
        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            return ports[int(choice) - 1][0]
        print("  Invalid choice — enter a number from the list (or a port name).")


class ArduinoController:
    """Thin, reconnecting wrapper around the serial link to the traffic light."""

    def __init__(self, port: str, cfg: Config = CONFIG):
        self.port = port
        self.cfg = cfg
        self._ser: serial.Serial | None = None
        self._emergency_active = False

    # -- connection management --------------------------------------------
    def connect(self) -> bool:
        try:
            self._ser = serial.Serial(
                self.port, self.cfg.baud_rate, timeout=self.cfg.serial_timeout
            )
            # Give the board its auto-reset settling time.
            time.sleep(2.0)
            self._ser.reset_input_buffer()
            log.info("Connected to traffic light on %s @ %d baud", self.port, self.cfg.baud_rate)
            return True
        except serial.SerialException as e:
            log.error("Could not open %s: %s", self.port, e)
            self._ser = None
            return False

    def _ensure_connection(self) -> bool:
        if self._ser and self._ser.is_open:
            return True
        log.warning("Serial link down — attempting to reconnect to %s ...", self.port)
        return self.connect()

    # -- commands ----------------------------------------------------------
    def _send(self, cmd: bytes) -> bool:
        if not self._ensure_connection():
            return False
        try:
            self._ser.write(cmd)  # type: ignore[union-attr]
            self._ser.flush()     # type: ignore[union-attr]
            return True
        except serial.SerialException as e:
            log.error("Write failed (%s) — will retry on next command", e)
            self._close_quietly()
            return False

    def raise_emergency(self) -> bool:
        """Force the lane open for an approaching convoy (idempotent)."""
        if self._emergency_active:
            return True
        if self._send(self.cfg.emergency_cmd):
            self._emergency_active = True
            log.info(">>> EMERGENCY sent to traffic light (lane forced OPEN)")
            return True
        return False

    def clear_emergency(self) -> bool:
        """Release the lane back to normal IR-driven operation (idempotent)."""
        if not self._emergency_active:
            return True
        if self._send(self.cfg.clear_cmd):
            self._emergency_active = False
            log.info("<<< CLEAR sent to traffic light (normal operation resumed)")
            return True
        return False

    @property
    def emergency_active(self) -> bool:
        return self._emergency_active

    # -- teardown ----------------------------------------------------------
    def _close_quietly(self) -> None:
        try:
            if self._ser:
                self._ser.close()
        except serial.SerialException:
            pass
        self._ser = None

    def close(self) -> None:
        # Best-effort: leave the light in a safe (normal) state on exit.
        if self._emergency_active:
            self._send(self.cfg.clear_cmd)
        self._close_quietly()
