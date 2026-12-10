import csv
import logging
import signal
import time
from pathlib import Path
import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets
from .acquisition import Acquisition
from . import detection, detection_legacy
from .detection import MIN_DISTANCE, MAX_DISTANCE

DETECTORS = {'tracking': detection.PersonTracker, 'legacy': detection_legacy.MissingReturnDetector}


scan_log = logging.getLogger('s3000.scan')
scan_log.setLevel(logging.DEBUG)


class Window(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.worker = None
        self.paused = False
        self.shown = None
        self.detector_class = DETECTORS[getattr(args, 'detector', 'tracking')]
        self.detector = self.detector_class()
        self.processed_scan = None
        self.person_labels = []
        self.shown_room = None
        self.shown_relearns = 0
        self.relearn_notice_until = 0
        self.setWindowTitle('S3000 · Umgebung')
        self.resize(1180, 800)
        self.setStyleSheet('''
            QMainWindow, QWidget {background:#0b1420;color:#dce8f4;font-family:Sans Serif;font-size:13px;}
            QLabel#title {font-size:29px;font-weight:700;} QLabel#sub {color:#93a8be;}
            QGroupBox {border:1px solid #2b4056;border-radius:10px;margin-top:14px;padding:16px;}
            QGroupBox::title {subcontrol-origin:margin;left:14px;color:#80d9c7;}
            QComboBox,QLineEdit,QPushButton {background:#182a3c;border:1px solid #344d65;border-radius:6px;padding:9px;}
            QPushButton:hover {border-color:#43dfb7;} QPushButton:disabled {color:#617185;}
            QPushButton#start {background:#42dbb6;color:#08251f;font-weight:700;}
            QPlainTextEdit {background:#101f2e;border:0;padding:10px;font-family:monospace;}
        ''')
        root = QtWidgets.QWidget(); self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root); layout.setContentsMargins(25, 22, 25, 20); layout.setSpacing(14)
        title = QtWidgets.QLabel('Deine Umgebung'); title.setObjectName('title'); layout.addWidget(title)
        sub = QtWidgets.QLabel(
            '<span style="color:#ffd666">Gelb: Wände / feste Objekte</span> &nbsp;·&nbsp; '
            '<span style="color:#67ef8e">Grün: Personen</span> &nbsp;·&nbsp; '
            '<span style="color:#ff6677">Rot: von Personen verdeckt</span> &nbsp;·&nbsp; '
            '<span style="color:#8b98a8">Grau: für den Scanner nicht sichtbar</span>'
        )
        sub.setObjectName('sub'); layout.addWidget(sub)
        self.banner = QtWidgets.QLabel(); layout.addWidget(self.banner)
        toolbar = QtWidgets.QHBoxLayout(); layout.addLayout(toolbar)
        settings = QtWidgets.QPushButton('Verbindung & Aufzeichnung'); toolbar.addWidget(settings)
        self.relearn_button = QtWidgets.QPushButton('Referenz neu aufnehmen')
        self.relearn_button.clicked.connect(self.reset_detection)
        toolbar.addWidget(self.relearn_button)
        self.room_toggle = QtWidgets.QCheckBox('Raumlinien'); self.room_toggle.setChecked(True)
        self.room_toggle.toggled.connect(self.toggle_room)
        toolbar.addWidget(self.room_toggle)
        toolbar.addStretch()
        toolbar.addWidget(QtWidgets.QLabel('Sichtbereich'))
        self.view_range = QtWidgets.QComboBox()
        for distance in (3, 5, 10, 20, 50): self.view_range.addItem(f'{distance} m', distance)
        self.view_range.setCurrentIndex(2); toolbar.addWidget(self.view_range)
        reset_view = QtWidgets.QPushButton('Ansicht zentrieren'); toolbar.addWidget(reset_view)
        self.summary = QtWidgets.QLabel('Warte auf Messwerte …'); self.summary.setStyleSheet('font-size:20px;font-weight:600;padding:8px;'); layout.addWidget(self.summary)
        body = QtWidgets.QHBoxLayout(); layout.addLayout(body, 1)
        controls = QtWidgets.QGroupBox('DATENQUELLE')
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(controls); scroll.setFixedWidth(325); scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); body.addWidget(scroll)
        scroll.hide(); settings.clicked.connect(lambda: scroll.setVisible(not scroll.isVisible()))
        form = QtWidgets.QVBoxLayout(controls)
        self.mode = QtWidgets.QComboBox()
        for text, key in [('Simulation (ohne Hardware)', 'demo'), ('Seriell · nur Empfang', 'serial'), ('Aufzeichnung wiedergeben', 'replay')]: self.mode.addItem(text, key)
        self.mode.setCurrentIndex(['demo','serial','replay'].index(args.mode)); form.addWidget(self.mode)
        form.addWidget(QtWidgets.QLabel('Port')); self.port = QtWidgets.QComboBox(); self.port.setEditable(True); form.addWidget(self.port)
        self.refresh_button = QtWidgets.QPushButton('Ports aktualisieren'); self.refresh_button.clicked.connect(self.refresh); form.addWidget(self.refresh_button)
        form.addWidget(QtWidgets.QLabel('Baudrate · 8N1')); self.baud = QtWidgets.QComboBox(); self.baud.addItems(['9600','19200','38400','125000','250000','500000']); self.baud.setCurrentText(str(args.baud)); form.addWidget(self.baud)
        form.addWidget(QtWidgets.QLabel('Wiedergabedatei (.bin)')); self.replay = QtWidgets.QLineEdit(args.replay or ''); form.addWidget(self.replay)
        browse = QtWidgets.QPushButton('Datei auswählen'); browse.clicked.connect(self.choose_replay); form.addWidget(browse)
        form.addWidget(QtWidgets.QLabel('Rohdaten speichern (optional)')); self.record = QtWidgets.QLineEdit(args.record or ''); self.record.setPlaceholderText('captures/scan.bin'); form.addWidget(self.record)
        self.start_button = QtWidgets.QPushButton('Starten'); self.start_button.setObjectName('start'); self.start_button.clicked.connect(self.start); form.addWidget(self.start_button)
        self.stop_button = QtWidgets.QPushButton('Stoppen'); self.stop_button.clicked.connect(self.stop); form.addWidget(self.stop_button)
        self.pause_button = QtWidgets.QPushButton('Ansicht pausieren'); self.pause_button.clicked.connect(self.pause); form.addWidget(self.pause_button)
        export = QtWidgets.QPushButton('Sichtbaren Scan als CSV exportieren'); export.clicked.connect(self.export); form.addWidget(export)
        self.info = QtWidgets.QLabel(''); self.info.setWordWrap(True); form.addWidget(self.info); form.addStretch()
        warning = QtWidgets.QLabel('Keine Sicherheitsauswertung.\nKeine Konfigurationsbefehle.\n\nSensorvariante und RS422-Adapter vor realem Anschluss prüfen.'); warning.setWordWrap(True); form.addWidget(warning)
        right = QtWidgets.QVBoxLayout(); body.addLayout(right, 1)
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget(background='#0b1420'); self.plot.setAspectLocked(True); self.plot.showGrid(x=True,y=True,alpha=.2)
        self.plot.setLabel('bottom','X',units='m'); self.plot.setLabel('left','Y',units='m'); self.plot.setXRange(-8,8); self.plot.setYRange(-2,10)
        self.plot.setTitle('LINKS                         VORNE                         RECHTS', color='#93a8be')
        self.sectors = QtWidgets.QGraphicsPathItem()
        self.sectors.setPen(pg.mkPen('#ff6677', width=1.5))
        self.sectors.setBrush(pg.mkBrush(255, 65, 87, 53))
        self.sectors.setZValue(-1)
        self.plot.addItem(self.sectors, ignoreBounds=True)
        # Room model: grey = outside the scanner's line of sight, yellow lines = walls.
        self.shadow = QtWidgets.QGraphicsPathItem()
        self.shadow.setPen(pg.mkPen(None))
        self.shadow.setBrush(pg.mkBrush(120, 132, 148, 55))
        self.shadow.setZValue(-2)
        self.plot.addItem(self.shadow, ignoreBounds=True)
        self.walls = pg.PlotDataItem(pen=pg.mkPen('#ffd666', width=3), connect='pairs')
        self.static_objects = pg.ScatterPlotItem(pxMode=False, pen=pg.mkPen('#ffd666', width=2), brush=pg.mkBrush(255, 214, 102, 40))
        self.room_items = (self.shadow, self.walls, self.static_objects)
        self.plot.addItem(self.walls, ignoreBounds=True)
        self.plot.addItem(self.static_objects)
        self.points = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush('#96a7bf'))
        self.stationary_points = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush('#ffd666'))
        self.moving_points = pg.ScatterPlotItem(size=8, pen=None, brush=pg.mkBrush('#67ef8e'))
        self.point_layers = (self.points, self.stationary_points, self.moving_points)
        for layer in self.point_layers:
            self.plot.addItem(layer)
        # Tracked people: circle in metres plus an ID/speed label.
        self.person_markers = pg.ScatterPlotItem(pxMode=False, size=.7, pen=pg.mkPen('#67ef8e', width=2), brush=pg.mkBrush(103, 239, 142, 30))
        self.plot.addItem(self.person_markers)
        self.plot.plot([0],[0],symbol='t1',symbolSize=20,symbolBrush='#ffffff',pen=None)
        scanner_label = pg.TextItem('SCANNER',color='#ffffff',anchor=(.5,0)); scanner_label.setPos(0,-.15); self.plot.addItem(scanner_label)
        self.view_range.currentIndexChanged.connect(self.reset_view)
        reset_view.clicked.connect(self.reset_view); self.reset_view()
        right.addWidget(self.plot,1)
        self.metrics = QtWidgets.QLabel(); right.addWidget(self.metrics)
        self.details = QtWidgets.QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(80); right.addWidget(self.details)
        self.refresh()
        if args.port: self.port.setCurrentText(args.port)
        self.toggle_room(True)
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.update_view); self.timer.start(60)
        self.start()

    def reset_view(self):
        radius = self.view_range.currentData()
        self.plot.setXRange(-radius,radius,padding=.02); self.plot.setYRange(-radius*.15,radius,padding=.02)

    def refresh(self):
        from serial.tools.list_ports import comports
        old = self.port.currentText(); self.port.clear()
        for p in sorted(comports(), key=lambda p:(p.vid is None,p.device)): self.port.addItem(p.device)
        if old: self.port.setCurrentText(old)

    def choose_replay(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self,'Rohdaten öffnen','','Rohdaten (*.bin);;Alle Dateien (*)')
        if path: self.replay.setText(path)

    def start(self):
        self.stop()
        mode = self.mode.currentData()
        if mode == 'serial' and not self.port.currentText():
            self.banner.setText('Kein serieller Port gefunden/ausgewählt. Scanner per RS422-Adapter anschließen und „Ports aktualisieren“ drücken.'); return
        if mode == 'replay' and not self.replay.text():
            self.banner.setText('Bitte eine Rohdatendatei auswählen.'); return
        if self.record.text():
            try: Path(self.record.text()).parent.mkdir(parents=True,exist_ok=True)
            except OSError as e: self.banner.setText(str(e)); return
        self.worker = Acquisition(mode, self.port.currentText(), int(self.baud.currentText()), self.replay.text(), self.record.text())
        self.shown = None
        for layer in self.point_layers:
            layer.setData([], [])
        self.paused = False
        self.pause_button.setText('Ansicht pausieren')
        self.reset_detection()
        self.worker.start()
        for control in [self.mode,self.port,self.baud,self.replay,self.record,self.start_button,self.refresh_button]: control.setEnabled(False)
        self.stop_button.setEnabled(True)

    def stop(self):
        if self.worker: self.worker.stop()
        for control in [self.mode,self.port,self.baud,self.replay,self.record,self.start_button,self.refresh_button]: control.setEnabled(True)
        self.stop_button.setEnabled(False)

    def pause(self):
        self.paused = not self.paused
        self.pause_button.setText('Ansicht fortsetzen' if self.paused else 'Ansicht pausieren')

    def reset_detection(self):
        self.detector = self.detector_class()
        self.processed_scan = self.worker.snapshot()['scan'] if self.worker else None
        self.sectors.setPath(QtGui.QPainterPath())
        self.show_people([])
        self.show_room(None)
        self.stationary_points.setData([], [])
        self.moving_points.setData([], [])
        self.summary.setText('Warte auf Referenzscan')
        if self.worker and self.worker.record:
            scan_log.info('Referenzaufnahme gestartet · Datei %s', self.worker.record)

    def show_highlights(self, points, visible, highlights):
        unknown = visible & ~(highlights.stationary | highlights.moving)
        for layer, mask in zip(self.point_layers, (unknown, highlights.stationary, highlights.moving)):
            layer.setData(x=points[mask, 0], y=points[mask, 1])

        path = QtGui.QPainterPath()
        for start, end, radius in highlights.sectors:
            path.moveTo(0, 0)
            for angle in np.linspace(start, end, 24):
                path.lineTo(radius * np.cos(angle), radius * np.sin(angle))
            path.closeSubpath()
        self.sectors.setPath(path)
        self.show_people(getattr(highlights, 'people', []))

    def toggle_room(self, on):
        for item in self.room_items:
            item.setVisible(on)
        # With walls drawn, the raw static points only serve as faint texture.
        self.stationary_points.setSize(3 if on else 5)
        self.stationary_points.setBrush(pg.mkBrush(255, 214, 102, 90 if on else 255))

    def show_room(self, room):
        self.shown_room = room
        if room is None:
            self.shadow.setPath(QtGui.QPainterPath())
            self.walls.setData([], [])
            self.static_objects.setData([], [])
            return
        xs, ys = [], []
        for seg in room.segments:
            xs += [seg.x1, seg.x2]; ys += [seg.y1, seg.y2]
        self.walls.setData(xs, ys)
        self.static_objects.setData(x=[o.x for o in room.objects], y=[o.y for o in room.objects],
                                    size=[2 * o.radius for o in room.objects])
        # Shadow = large square minus the visibility polygon (odd-even fill).
        path = QtGui.QPainterPath()
        path.setFillRule(QtCore.Qt.FillRule.OddEvenFill)
        path.addRect(QtCore.QRectF(-60, -60, 120, 120))
        path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in room.visibility]))
        self.shadow.setPath(path)

    def show_people(self, people):
        self.person_markers.setData(x=[p.x for p in people], y=[p.y for p in people])
        for label in self.person_labels:
            self.plot.removeItem(label)
        self.person_labels = []
        for person in people:
            label = pg.TextItem(f'P{person.id} · {person.speed:.1f} m/s', color='#67ef8e', anchor=(.5, 1.3))
            label.setPos(person.x, person.y)
            self.plot.addItem(label)
            self.person_labels.append(label)

    def update_view(self):
        if not self.worker: return
        s = self.worker.snapshot(); stats = s['stats']; scan = s['scan']
        age = time.monotonic()-s['last_scan'] if s['last_scan'] else None
        stale = age is None or age > 2
        origin = {'demo':'SIMULATION — synthetische Daten','serial':'HARDWARE — passiver Empfang','replay':'WIEDERGABE — Herkunft siehe .bin.json'}[self.worker.mode]
        self.banner.setText(origin+'  |  '+s['state']+('  |  KEINE AKTUELLEN DATEN' if stale else ''))
        self.banner.setStyleSheet('color:#f1c477;padding:9px;background:#152638;border-radius:6px;')
        self.metrics.setText(f"Bytes: {stats.get('bytes',0):,}    Scans: {stats.get('scans',0)}    CRC-Fehler: {stats.get('crc_errors',0)}    Nicht unterstützt: {stats.get('unsupported',0)}")
        if scan:
            self.info.setText(f"Protokoll: 0x{scan.version:04x}\nScan: {scan.number}\nPunkte: {len(scan.words)}\nAlter: {age:.1f} s\nStatus: 0x{scan.status:04x}" + (' (Lockout)' if scan.status == 1 else ''))
            if not stale and not self.paused and scan is not self.processed_scan:
                distances = np.asarray(scan.distances)
                points = np.asarray(scan.points())
                visible = (distances > 0) & (distances <= MAX_DISTANCE)
                highlights = self.detector.update(scan, s['last_scan'])
                room = getattr(self.detector, 'room', None)
                if room is not self.shown_room:
                    self.show_room(room)
                relearns = getattr(self.detector, 'relearns', 0)
                if relearns != self.shown_relearns:
                    self.shown_relearns = relearns
                    self.relearn_notice_until = time.monotonic() + 4
                    scan_log.warning('Szene stark verändert (Scanner bewegt?) · Referenz wird neu aufgenommen')
                self.show_highlights(points, visible, highlights)
                moving_count = np.count_nonzero(highlights.moving)
                people = getattr(highlights, 'people', None)
                if self.worker.record:
                    short_returns = np.count_nonzero(visible & (distances < MIN_DISTANCE))
                    sectors = [(round(np.degrees(a), 1), round(np.degrees(b), 1), round(r, 2))
                               for a, b, r in highlights.sectors]
                    scan_log.debug(
                        'scan=%d status=0x%04x bytes=%d scans=%d crc=%d punkte=%d zu_nah=%d '
                        'referenz=%s gelb=%d gruen=%d fehlende_punkte=%d kandidaten=%d sektoren_grad_m=%s personen=%s',
                        scan.number, scan.status, stats.get('bytes', 0), stats.get('scans', 0),
                        stats.get('crc_errors', 0), np.count_nonzero(visible), short_returns,
                        self.detector.reference is not None, np.count_nonzero(highlights.stationary),
                        moving_count, self.detector.missing_count, self.detector.cluster_count, sectors,
                        [(p.id, round(p.x, 2), round(p.y, 2), round(p.speed, 2)) for p in people or []],
                    )
                self.processed_scan = self.shown = scan
                if time.monotonic() < self.relearn_notice_until:
                    self.summary.setText('Scanner bewegt? Szene stark verändert · Raum wird neu erfasst')
                elif getattr(highlights, 'blinded', False):
                    self.summary.setText('Scan verworfen · Scanner geblendet / Lockout (keine gültigen Distanzen)')
                elif self.detector.reference is None:
                    self.summary.setText('Referenz wird aufgenommen · Szene kurz unverändert lassen')
                elif people is not None:
                    text = f'Personen: {len(people)}'
                    if room is not None:
                        text += f'  ·  Wände: {len(room.segments)} ({room.wall_length:.1f} m)  ·  Objekte: {len(room.objects)}'
                    self.summary.setText(text)
                else:
                    self.summary.setText(f'Grüne Punkte: {moving_count}  ·  Rote Bereiche: {len(highlights.sectors)}')
        self.sectors.setVisible(not stale)
        for layer in (*self.point_layers, self.person_markers, *self.person_labels):
            layer.setVisible(not stale)
        if stale: self.summary.setText('Keine aktuellen Scans')
        elif self.paused: self.summary.setText('Ansicht pausiert')
        detail = s['error'] or 'Graue Punkte lassen sich noch keinem Bereich zuordnen.'
        if self.shown_room is not None and self.shown_room.blind_sectors:
            blind = ', '.join(f'{np.degrees(a):.0f}–{np.degrees(b):.0f}°' for a, b in self.shown_room.blind_sectors)
            detail += f'  ·  Blockiert direkt am Fenster: {blind}'
        detail += '\nReferenz aufnehmen, während die festen Objekte sichtbar sind und niemand vorbeigeht.'
        if self.paused: detail += '\nANSICHT PAUSIERT — Empfang und Aufzeichnung laufen weiter.'
        self.details.setPlainText(detail)
        if self.worker.thread and not self.worker.thread.is_alive():
            for control in [self.mode,self.port,self.baud,self.replay,self.record,self.start_button,self.refresh_button]: control.setEnabled(True)
            self.stop_button.setEnabled(False)

    def export(self):
        if not self.shown:
            QtWidgets.QMessageBox.information(self,'Export','Noch kein Scan sichtbar.'); return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'Scan exportieren','scan.csv','CSV (*.csv)')
        if not path: return
        try:
            with open(path,'w',newline='') as f:
                writer=csv.writer(f); writer.writerow(['source','scan','status','index','angle_rad','distance_m','x_m','y_m','flags','raw_word'])
                for i,(angle,r,(x,y),flags,word) in enumerate(zip(self.shown.angles,self.shown.distances,self.shown.points(),self.shown.flags,self.shown.words)):
                    writer.writerow([self.worker.mode,self.shown.number,self.shown.status,i,angle,r,x,y,flags,word])
        except OSError as e: QtWidgets.QMessageBox.warning(self,'Export fehlgeschlagen',str(e))

    def closeEvent(self,event):
        self.stop(); event.accept()


def launch(args):
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window=Window(args); window.show()
    # Qt's event loop swallows SIGINT; route Ctrl+C to a clean window close
    # (stops acquisition, closes the port) instead of a traceback in a slot.
    signal.signal(signal.SIGINT, lambda *_: window.close())
    return app.exec()
