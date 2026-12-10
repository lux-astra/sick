"""Background thread: read scans (serial, replay or simulation) and process every one.

Detection runs here, on every scan, so tracking never skips scans because the
window is busy drawing. The GUI only picks up the latest result.

Timestamps: live scans use the arrival time. Replay and simulation use the
scanner's scan period (SCAN_PERIOD) so tracking sees real time steps, and they
are paced to real time (replay speed adjustable).
"""
from dataclasses import dataclass
import logging
import threading
import time

from .detection import Detector
from .protocol import StreamDecoder
from .simulator import SCAN_PERIOD, demo_scene


@dataclass
class Snapshot:
    scan: object                 # latest protocol.Scan or None
    result: object               # latest detection.Result or None
    received: float | None       # time.monotonic() of the latest scan
    state: str
    error: str
    stats: dict
    finished: bool               # replay reached its end


class Acquisition:
    def __init__(self, mode='demo', port='', baud=500000, replay='', speed=1., record=''):
        self.mode, self.port, self.baud, self.replay = mode, port, baud, replay
        self.record = record             # live mode: also save the raw stream to this file
        self.speed = max(.05, speed)
        self.decoder = StreamDecoder()
        self.detector = Detector()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._scan = self._result = self._received = None
        self._state, self._error, self._finished = 'Bereit', '', False
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name='acquisition', daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=2)

    def reset(self):
        """Forget background, room and people; relearn from the next scans."""
        self._reset.set()

    def snapshot(self):
        with self._lock:
            return Snapshot(self._scan, self._result, self._received, self._state,
                            self._error or self.decoder.last_error, dict(self.decoder.stats), self._finished)

    def _set_state(self, state, error=''):
        with self._lock:
            self._state, self._error = state, error

    def _process(self, scan, timestamp):
        if self._reset.is_set():
            self._reset.clear()
            self.detector = Detector()
        result = self.detector.update(scan, timestamp)
        with self._lock:
            self._scan, self._result, self._received = scan, result, time.monotonic()

    def _run(self):
        try:
            {'serial': self._run_serial, 'replay': self._run_replay}.get(self.mode, self._run_demo)()
        except Exception as e:      # shown in the window; the thread ends
            logging.exception('Acquisition failed')
            self._set_state('Fehler', str(e))

    def _run_serial(self):
        import serial
        port = serial.Serial(port=None, baudrate=self.baud, timeout=.1, exclusive=True, bytesize=8,
                             parity='N', stopbits=1, xonxoff=False, rtscts=False, dsrdtr=False)
        port.dtr = port.rts = False          # passive: never send anything to the scanner
        port.port = self.port
        port.open()
        self._set_state('Verbunden · warte auf Scans')
        recording = open(self.record, 'ab') if self.record else None
        try:
            while not self._stop.is_set():
                data = port.read(max(1, min(4096, port.in_waiting)))
                if recording and data:
                    recording.write(data)    # raw bytes, replay with --replay FILE
                for scan in self.decoder.feed(data):
                    self._process(scan, time.monotonic())
                    self._set_state('Empfange Scans' + (' · Aufnahme' if recording else ''))
        finally:
            port.close()
            if recording:
                recording.close()

    def _run_replay(self):
        self._set_state('Wiedergabe')
        with open(self.replay, 'rb') as source:
            started = time.monotonic()
            virtual = 0.
            while not self._stop.is_set():
                data = source.read(1024)
                if not data:
                    break
                for scan in self.decoder.feed(data):
                    virtual += SCAN_PERIOD
                    delay = started + virtual / self.speed - time.monotonic()
                    if delay > 0 and self._stop.wait(delay):
                        return
                    self._process(scan, virtual)
        with self._lock:
            self._finished = True
        self._set_state('Ende der Aufzeichnung')

    def _run_demo(self):
        from .protocol import decode
        self._set_state('Simulation')
        scene = demo_scene()
        started = time.monotonic()
        number = 0
        while not self._stop.is_set():
            delay = started + number * SCAN_PERIOD - time.monotonic()
            if delay > 0 and self._stop.wait(delay):
                return
            frame = scene.frame(number)
            self.decoder.stats['bytes'] += len(frame)
            self.decoder.stats['scans'] += 1
            self._process(decode(frame), number * SCAN_PERIOD)
            number += 1
