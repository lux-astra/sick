import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import threading
import time
from datetime import datetime, timezone
from .protocol import StreamDecoder
from .simulator import make_frame


class Acquisition:
    def __init__(self, mode='demo', port='', baud=38400, replay='', record='', pace=.1):
        self.mode, self.port, self.baud = mode, port, baud
        self.replay, self.record, self.pace = replay, record, pace
        self.decoder = StreamDecoder()
        self.latest = None
        self.last_scan = None
        self.state = 'Bereit'
        self.error = ''
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)

    def snapshot(self):
        with self.lock:
            return dict(scan=self.latest, last_scan=self.last_scan, state=self.state,
                        error=self.error or self.decoder.last_error, stats=dict(self.decoder.stats))

    def set_state(self, state, error=''):
        with self.lock:
            self.state, self.error = state, error
        logging.info('%s %s', state, error)

    def run(self):
        source = capture = None
        try:
            if self.record:
                path = Path(self.record)
                # Never silently overwrite a capture.
                capture = path.open('xb')
                metadata = {'source': self.mode, 'synthetic': self.mode == 'demo',
                            'port': self.port, 'baud': self.baud,
                            'created_utc': datetime.now(timezone.utc).isoformat(),
                            'format': 'raw serial bytes; replay timing is approximate'}
                Path(str(path)+'.json').write_text(json.dumps(metadata, indent=2))
            if self.mode == 'serial':
                import serial
                source = serial.Serial(port=None, baudrate=self.baud, timeout=.1, exclusive=True,
                                       bytesize=8, parity='N', stopbits=1, xonxoff=False, rtscts=False, dsrdtr=False)
                source.dtr = False
                source.rts = False
                source.port = self.port
                source.open()
                self.set_state('Verbunden · warte auf Telegramme')
            elif self.mode == 'replay':
                source = open(self.replay, 'rb')
                self.set_state('Wiedergabe · Zeitverlauf angenähert')
            else:
                self.set_state('SIMULATION · keine echten Messdaten')
            number = 0
            started = last_warning = time.monotonic()
            while not self.stop_event.is_set():
                if self.mode == 'demo':
                    # Let the viewer learn the fixed room before the object enters.
                    data = make_frame(number, include_object=number >= 20)
                    number += 1
                else:
                    data = source.read(2048 if self.mode == 'replay' else min(4096, max(1, source.in_waiting)))
                    if not data and self.mode == 'replay':
                        self.set_state('Wiedergabe beendet')
                        break
                if capture and data:
                    capture.write(data)
                    capture.flush()
                with self.lock:
                    before = self.decoder.stats['crc_errors'] + self.decoder.stats['unsupported']
                    scans = self.decoder.feed(data)
                    if scans:
                        self.latest = scans[-1]
                        self.last_scan = time.monotonic()
                    after = self.decoder.stats['crc_errors'] + self.decoder.stats['unsupported']
                now = time.monotonic()
                if after > before and now-last_warning >= 2:
                    logging.warning(self.decoder.last_error)
                    last_warning = now
                if self.mode == 'serial' and now - (self.last_scan or started) > 5 and now-last_warning >= 5:
                    self.set_state('Keine gültigen Scans seit mindestens 5 s', 'Baudrate / RS422 / Dauerausgabe prüfen')
                    last_warning = now
                elif scans and self.mode == 'serial':
                    with self.lock:
                        self.state, self.error = 'Empfange Scans', ''
                if self.mode != 'serial':
                    self.stop_event.wait(self.pace)
        except Exception as e:
            self.set_state('Fehler', str(e))
            logging.exception('Erfassung fehlgeschlagen')
        finally:
            if source:
                source.close()
            if capture:
                capture.close()
                stats = self.snapshot()['stats']
                logging.info(
                    'Aufnahme gespeichert: %s · Bytes=%d Scans=%d CRC-Fehler=%d Nicht unterstützt=%d',
                    self.record, stats.get('bytes', 0), stats.get('scans', 0),
                    stats.get('crc_errors', 0), stats.get('unsupported', 0),
                )
            if self.stop_event.is_set():
                self.set_state('Gestoppt')


def setup_logging(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    handlers = [console, RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3)]
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=handlers)
