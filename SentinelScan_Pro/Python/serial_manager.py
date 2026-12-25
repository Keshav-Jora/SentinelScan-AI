"""Thread-safe serial reader with connection-scoped readers and bounded queue."""
import logging
import queue
import threading
import time

import serial
from serial import SerialException
from serial.tools import list_ports
from config import SERIAL_TIMEOUT, SERIAL_RESET_DELAY


class SerialManager:
    MESSAGE_BUFFER_SIZE = 2048
    PRIORITY_PREFIXES = ("EVENT:", "SYSTEM:RESET", "SENTINELSCAN:READY", "__CONNECTION_ERROR__:")

    def __init__(self):
        self.messages = queue.Queue(maxsize=self.MESSAGE_BUFFER_SIZE)
        self.dropped_messages = 0
        self.connection = None
        self._thread = None
        self._reader_stop = None
        self._lock = threading.RLock()
        self._connect_lock = threading.Lock()
        self._closed = False
        self._generation = 0
        self._port = None

    @staticmethod
    def discover_ports():
        """Return currently enumerated serial devices (device, description, HWID)."""
        try:
            ports = list_ports.comports()
        except Exception as exc:
            logging.warning("Serial port discovery failed: %s", exc)
            return ()
        return tuple(sorted(
            ((str(port.device), str(port.description or "Serial device"),
              str(port.hwid or "")) for port in ports),
            key=lambda item: item[0].casefold(),
        ))

    @property
    def port(self):
        with self._lock:
            return self._port

    @classmethod
    def _resolve_port(cls, requested):
        """Resolve AUTO or a saved choice without guessing between devices."""
        devices = cls.discover_ports()
        requested = str(requested or "AUTO").strip()
        if requested.upper() == "AUTO":
            if len(devices) == 1:
                return devices[0][0], None
            if not devices:
                return None, "No serial devices were detected. Reconnect the Arduino and refresh the port list."
            names = ", ".join(item[0] for item in devices)
            return None, f"Multiple serial devices were detected ({names}). Choose the Arduino port in Settings."

        match = next((item[0] for item in devices
                      if item[0].casefold() == requested.casefold()), None)
        if match:
            return match, None
        if len(devices) == 1:
            return devices[0][0], (
                f"Saved port {requested} is not present; trying the only detected port {devices[0][0]}."
            )
        if len(devices) > 1:
            names = ", ".join(item[0] for item in devices)
            return None, f"Saved port {requested} is not present. Detected ports: {names}. Choose one in Settings."
        # Preserve support for explicitly configured virtual/test ports when
        # the platform enumerator itself has no entries.
        return requested, None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self.connection is not None and self.connection.is_open

    def connect(self, port: str, baud_rate: int = 9600) -> tuple[bool, str]:
        # The UI normally guards this, but SerialManager is also used by tests
        # and integrations. Serialize attempts so one instance cannot create
        # competing open/reader sequences.
        if not self._connect_lock.acquire(blocking=False):
            return False, "A serial connection attempt is already in progress."
        try:
            return self._connect_once(port, baud_rate)
        finally:
            self._connect_lock.release()

    def _connect_once(self, port: str, baud_rate: int) -> tuple[bool, str]:
        with self._lock:
            if self._closed:
                return False, "Application is closing."
        self.disconnect()
        with self._lock:
            if self._closed:
                return False, "Application is closing."
            old_thread = self._thread
        if old_thread is not None and old_thread.is_alive():
            return False, "Previous serial reader is still stopping; retry shortly."

        selected_port, resolution_note = self._resolve_port(port)
        if not selected_port:
            return False, resolution_note

        connection = None
        stop_event = threading.Event()
        with self._lock:
            generation = self._generation
            self._reader_stop = stop_event
        try:
            # Windows opens serial handles exclusively by default; this keeps
            # Arduino IDE and other SentinelScan instances from sharing COM.
            connection = serial.Serial(
                selected_port, baud_rate, timeout=SERIAL_TIMEOUT
            )
            with self._lock:
                if self._closed or self._generation != generation:
                    connection.close()
                    return False, "Connection cancelled."
                self.connection = connection
                self._port = selected_port
            # Opening many Arduino boards resets their MCU; allow the bootloader
            # to finish while keeping cancellation prompt.
            if stop_event.wait(max(0.0, SERIAL_RESET_DELAY)):
                connection.close()
                return False, "Connection cancelled."
            connection.reset_input_buffer()
            thread = threading.Thread(
                target=self._reader, args=(connection, stop_event, generation),
                daemon=True, name=f"SentinelScanSerial-{generation}",
            )
            with self._lock:
                if self._closed or self._generation != generation:
                    connection.close()
                    return False, "Connection cancelled."
                self._thread = thread
                # Start under the state lock. Otherwise disconnect could run
                # after publishing _thread but before start(), then connect
                # could return success after the handle had already closed.
                thread.start()
            prefix = f"{resolution_note} " if resolution_note else ""
            return True, f"{prefix}Connected to {selected_port} at {baud_rate} baud."
        except Exception as exc:
            if connection is not None:
                try:
                    connection.close()
                except (SerialException, OSError):
                    logging.exception("Could not close failed serial connection")
            with self._lock:
                if self.connection is connection:
                    self.connection = None
            with self._lock:
                self._port = None
            detail = str(exc)
            if isinstance(exc, (SerialException, OSError)) and (
                    "access is denied" in detail.casefold()
                    or "permissionerror" in detail.casefold()
                    or getattr(exc, "winerror", None) == 5):
                detail = (
                    f"{selected_port} is already in use. Disconnect SentinelScan or close "
                    "Arduino IDE Serial Monitor/another serial application, then reconnect."
                )
            logging.exception("Serial connection failed on %s", selected_port)
            return False, detail

    def _reader(self, connection, stop_event, generation):
        while not stop_event.is_set():
            if not connection.is_open:
                if not stop_event.is_set():
                    self._enqueue(
                        "__CONNECTION_ERROR__:Serial device closed unexpectedly.",
                        generation,
                    )
                break
            try:
                raw = connection.readline()
                if raw:
                    message = raw.decode("utf-8", errors="replace").strip()
                    if message:
                        logging.info("SERIAL RX [%s] %s", self.port or "port", message)
                        self._enqueue(message, generation)
            except (SerialException, OSError) as exc:
                if not stop_event.is_set():
                    self._enqueue(f"__CONNECTION_ERROR__:{exc}", generation)
                    logging.exception("Serial reader failed")
                try:
                    connection.close()
                except (SerialException, OSError):
                    logging.exception("Could not close failed serial reader")
                with self._lock:
                    if self.connection is connection:
                        self.connection = None
                        self._port = None
                break
        with self._lock:
            if self.connection is connection and not connection.is_open:
                self.connection = None
                self._port = None

    def _enqueue(self, message: str, generation=None):
        """Never block the reader; keep source generation attached to each line."""
        with self._lock:
            generation = self._generation if generation is None else generation
            if generation != self._generation:
                self.dropped_messages += 1
                return
        item = (generation, message)
        try:
            self.messages.put_nowait(item)
            return
        except queue.Full:
            pass
        if message.startswith(self.PRIORITY_PREFIXES):
            try:
                self.messages.get_nowait()
                self.dropped_messages += 1
            except queue.Empty:
                pass
            try:
                self.messages.put_nowait(item)
                return
            except queue.Full:
                pass
        self.dropped_messages += 1

    def drain(self, limit=256) -> list[str]:
        result = []
        while len(result) < max(1, int(limit)):
            try:
                item = self.messages.get_nowait()
            except queue.Empty:
                break
            # Accept plain strings for compatibility with callers/tests that
            # inject messages directly; generation-tagged stale messages drop.
            if isinstance(item, tuple) and len(item) == 2:
                generation, message = item
                with self._lock:
                    if generation != self._generation:
                        continue
            else:
                message = item
            result.append(message)
        return result

    def disconnect(self):
        with self._lock:
            self._generation += 1
            stop_event = self._reader_stop
            if stop_event is not None:
                stop_event.set()
            connection = self.connection
            self.connection = None
            self._port = None
            thread = self._thread
        if connection is not None:
            try:
                if connection.is_open:
                    connection.close()
            except (SerialException, OSError):
                logging.exception("Serial close failed")
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        self._clear_messages()

    def _clear_messages(self):
        while True:
            try:
                self.messages.get_nowait()
            except queue.Empty:
                return

    def shutdown(self):
        with self._lock:
            self._closed = True
        self.disconnect()
