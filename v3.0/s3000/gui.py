"""Viewer window.

Two modes:
* normal: no buttons, just the view. Optional fixed view distance.
* controls: adds a toolbar (relearn, settings, pause, fit view) and a slider
  with text input for the view distance; mouse pan/zoom is enabled.

Keyboard (both modes): S settings (incl. view distance), R reset, Space pause,
+ / - view distance, 0 maximum distance, F11 fullscreen.
"""
import time

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from .background import MAX_DISTANCE, MIN_DISTANCE
from .room import near_edges, object_edges, segment_array, surface_connections


BACKGROUND = '#0b1420'
SCANNED_COLOR = '#22515b'
PEOPLE_COLOR = '#67ef8e'
OBJECT_COLOR = '#ffd666'
SCAN_COLOR = '#a0aab6'
TOOLBAR_STYLE = '#182a3c'
ZOOM_INTERVAL = .5               # s between automatic zoom adjustments
STALE_SECONDS = 2.
MIN_RANGE, MAX_RANGE = .5, MAX_DISTANCE
RANGE_TOOLTIP = 'Meter (0,5–49) oder „max“; ungültig = maximale Sichtweite'
POINT_LINE_TOLERANCE = .07
DEFAULT_FPS = 12


RANGE_MESSAGES = {
    'nan': ('„{raw}“ ist keine Zahl – maximale Sichtweite', "'{raw}' is not a number, using maximum view distance"),
    'nonfinite': ('„{raw}“ ist keine gültige Zahl – maximale Sichtweite',
                  "'{raw}' is not a valid number, using maximum view distance"),
    'nonpositive': ('Sichtweite muss größer als 0 sein – maximale Sichtweite',
                    'view distance must be greater than 0, using maximum view distance'),
    'above': ('Über dem Messbereich (max. {max} m) – maximale Sichtweite',
              'above the measuring range (max. {max} m), using maximum view distance'),
    'below': ('Minimum ist {min} m – auf {min} m gesetzt', 'minimum is {min} m, using {min} m'),
}


def describe_range(text, english=False):
    """Parse a view distance and explain what happened to it.

    Returns (value, message): value is metres or None for the maximum
    distance, message is None when the input was used as typed, otherwise a
    short explanation of the correction (German for the window, English for
    the terminal).
    """
    def explain(key):
        return RANGE_MESSAGES[key][english].format(raw=raw[:20], min=format_range(MIN_RANGE),
                                                   max=format_range(MAX_RANGE))

    if text is None:
        return None, None
    raw = str(text).strip()
    if raw.lower() in ('', 'max', 'maximum', 'auto'):
        return None, None
    try:
        value = float(raw.replace(',', '.').removesuffix('m').removesuffix('M').strip())
    except (ValueError, OverflowError):
        return None, explain('nan')
    if not np.isfinite(value):
        return None, explain('nonfinite')
    if value <= 0:
        return None, explain('nonpositive')
    if value == MAX_RANGE:
        return None, None
    if value > MAX_RANGE:
        return None, explain('above')
    if value < MIN_RANGE:
        return MIN_RANGE, explain('below')
    return float(value), None


def parse_range(text):
    """View distance in metres, or None for the maximum (automatic) distance.

    Missing, 'max' or anything invalid means maximum; numbers are clamped to
    the scanner's range.
    """
    return describe_range(text)[0]


def format_range(value):
    return 'Max' if value is None else f'{value:.1f}'.rstrip('0').rstrip('.')


def area_path(ranges, ray_edges):
    vertices = np.zeros((2 * len(ranges) + 1, 2))
    vertices[1:] = (ranges[:, None, None] * ray_edges).reshape(-1, 2)
    path = pg.arrayToQPath(vertices[:, 0], vertices[:, 1], finiteCheck=False)
    path.closeSubpath()
    return path


def edge_path(edges):
    path = QtGui.QPainterPath()
    for (x1, y1), (x2, y2) in edges:
        path.moveTo(x1, y1)
        path.lineTo(x2, y2)
    return path


def clip_edges(edges, radius):
    """Clip line segments to a circle around the sensor."""
    if radius is None or not len(edges):
        return edges
    a, b = edges[:, 0], edges[:, 1]
    d = b - a
    qa = np.sum(d * d, axis=1)
    qb = 2 * np.sum(a * d, axis=1)
    qc = np.sum(a * a, axis=1) - radius ** 2
    disc = qb * qb - 4 * qa * qc
    keep = (disc > 0) & (qa > 1e-12)
    root = np.sqrt(np.where(keep, disc, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t0 = np.clip((-qb - root) / (2 * qa), 0, 1)
        t1 = np.clip((-qb + root) / (2 * qa), 0, 1)
    keep &= t1 > t0
    clipped = np.stack((a + t0[:, None] * d, a + t1[:, None] * d), axis=1)
    return clipped[keep]


class ScanWindow(QtWidgets.QWidget):
    def __init__(self, worker, *, controls=False, view_range=None, fps=DEFAULT_FPS):
        super().__init__()
        self.worker = worker
        self.controls = controls
        self.view_range = view_range
        self.paused = False
        self.manual_view = False
        self.last_result = None
        self.shown_room = None
        self.person_labels = {}
        self.scan_angles = None
        self.scan_directions = None
        self.ray_edges = None
        self.seen_ranges = None
        self.latest_points = np.empty((0, 2))
        self.static_edges = np.empty((0, 2, 2))
        self.coverage_range = None
        self.zoom_bounds = None
        self.next_zoom_at = 0.
        self.status_message = ''
        self.range_fields = []

        suffix = {'demo': ' · Simulation', 'replay': ' · Aufzeichnung'}.get(worker.mode, '')
        self.setWindowTitle('S3000 · Umgebung' + suffix)
        self.resize(940 if controls else 880, 700 if controls else 660)
        self.setStyleSheet(f'''
            QWidget {{ background: {BACKGROUND}; color: #dce8f4; font-size: 14px; }}
            QLabel#title {{ font-size: 26px; font-weight: bold; }}
            QLabel#status {{ color: #a4b7ca; }}
            QLabel#people {{ color: {PEOPLE_COLOR}; font-weight: bold; }}
            QLabel#objects {{ color: {OBJECT_COLOR}; font-weight: bold; }}
            QLabel#hint {{ color: #93a8be; }}
            QPushButton, QLineEdit {{ background: {TOOLBAR_STYLE}; border: 1px solid #344d65;
                                      border-radius: 6px; padding: 6px 10px; }}
            QPushButton:hover {{ border-color: #43dfb7; }}
            QPushButton:checked {{ background: #2b4a3f; border-color: {PEOPLE_COLOR}; }}
            QLineEdit[invalid="true"] {{ border-color: #ff6677; }}
            QSlider::groove:horizontal {{ height: 4px; background: #344d65; border-radius: 2px; }}
            QSlider::handle:horizontal {{ background: {PEOPLE_COLOR}; width: 14px; margin: -6px 0;
                                          border-radius: 7px; }}
        ''')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(10)

        title = QtWidgets.QLabel('Deine Umgebung')
        title.setObjectName('title')
        layout.addWidget(title)

        counts = QtWidgets.QHBoxLayout()
        counts.setSpacing(22)
        self.people = QtWidgets.QLabel('Personen: —')
        self.people.setObjectName('people')
        self.objects = QtWidgets.QLabel('Objekte: —')
        self.objects.setObjectName('objects')
        counts.addWidget(self.people)
        counts.addWidget(self.objects)
        counts.addStretch()
        self.range_hint = QtWidgets.QLabel()
        self.range_hint.setObjectName('hint')
        counts.addWidget(self.range_hint)
        layout.addLayout(counts)

        self.toolbar = self._build_toolbar() if controls else None
        if self.toolbar is not None:
            layout.addWidget(self.toolbar)

        layout.addWidget(self._build_plot(), stretch=1)
        legend_widget = self._build_legend()
        layout.addWidget(legend_widget)

        self.status = QtWidgets.QLabel('Warte auf Messwerte …')
        self.status.setObjectName('status')
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        policy = self.status.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.status.setSizePolicy(policy)
        layout.addWidget(self.status)

        self.layer_items = {
            'coverage': ('Gescanntes Gebiet', (self.scanned_area,)),
            'grid': ('Meterraster', (self.grid,)),
            'range_ring': ('Sichtweitenkreis', (self.range_ring,)),
            'points': ('Messpunkte', (self.scan_points,)),
            'scan_lines': ('Graue Scanlinien', (self.scan_lines,)),
            'wall_lines': ('Wandlinien', (self.wall_lines,)),
            'hidden_walls': ('Verdeckte Wandabschnitte (gestrichelt)', (self.hidden_lines,)),
            'object_lines': ('Objektumrisse', (self.object_lines,)),
            'people': ('Personenmarker', (self.person_markers, self.coasting_markers)),
            'trails': ('Personenspuren', (self.trails,)),
            'person_ids': ('Personen-IDs', ()),
            'sensor': ('Sensormarker', (self.sensor_marker,)),
            'sensor_label': ('Sensorbeschriftung', (self.sensor_label,)),
            'counts': ('Personen- und Objektzähler', (self.people, self.objects, self.range_hint)),
            'legend': ('Legende', (legend_widget,)),
            'title': ('Titel', (title,)),
            'status': ('Statusmeldungen', ()),
        }
        self.settings = QtCore.QSettings('S3000', 'ScanViewer')
        self._build_settings_dialog()
        self._build_shortcuts()
        self.set_view_range(view_range)

        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.refresh)
        self.timer.start((1000 + fps - 1) // fps)
        self.worker.start()

    # ----------------------------------------------------------- building
    def _build_toolbar(self):
        bar = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        relearn = QtWidgets.QPushButton('Reset')
        relearn.setToolTip('Raum und Personen vergessen und neu erfassen (R)')
        relearn.clicked.connect(self.reset_detection)
        settings = QtWidgets.QPushButton('Einstellungen')
        settings.setToolTip('Anzeigeebenen ein- und ausblenden (S)')
        settings.clicked.connect(self.toggle_settings)
        self.pause_button = QtWidgets.QPushButton('Pause')
        self.pause_button.setCheckable(True)
        self.pause_button.setToolTip('Anzeige anhalten; Empfang und Erkennung laufen weiter (Leertaste)')
        self.pause_button.toggled.connect(self.set_paused)
        fit = QtWidgets.QPushButton('Ansicht anpassen')
        fit.setToolTip('Zoom und Verschiebung mit der Maus zurücksetzen')
        fit.clicked.connect(self.fit_now)
        for button in (relearn, settings, self.pause_button, fit):
            row.addWidget(button)
        row.addStretch()
        row.addWidget(QtWidgets.QLabel('Sichtweite'))
        self.range_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.range_slider.setRange(int(MIN_RANGE * 10), int(MAX_RANGE * 10))
        self.range_slider.setSingleStep(5)
        self.range_slider.setPageStep(10)
        self.range_slider.setFixedWidth(220)
        self.range_slider.setToolTip('Ganz rechts: maximale Sichtweite (automatischer Zoom)')
        self.range_slider.valueChanged.connect(self._slider_changed)
        self.range_input = self._range_field()
        row.addWidget(self.range_slider)
        row.addWidget(self.range_input)
        row.addWidget(QtWidgets.QLabel('m'))
        return bar

    def _build_plot(self):
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget(background=BACKGROUND, enableMenu=False)
        self.plot.setAspectLocked()
        self.plot.getPlotItem().hideButtons()
        self.plot.hideAxis('bottom')
        self.plot.hideAxis('left')
        self.plot.setMouseEnabled(x=self.controls, y=self.controls)
        self.plot.getViewBox().sigRangeChangedManually.connect(self._manual_view)

        self.scanned_area = QtWidgets.QGraphicsPathItem()
        self.scanned_area.setPen(pg.mkPen(None))
        self.scanned_area.setBrush(pg.mkBrush(SCANNED_COLOR))
        self.plot.addItem(self.scanned_area, ignoreBounds=True)

        self.grid = QtWidgets.QGraphicsPathItem()
        self.grid.setPen(pg.mkPen((170, 179, 190, 68), width=1))
        grid_path = QtGui.QPainterPath()
        limit = int(MAX_DISTANCE)
        for metre in range(-limit, limit + 1):
            grid_path.moveTo(metre, -limit)
            grid_path.lineTo(metre, limit)
            grid_path.moveTo(-limit, metre)
            grid_path.lineTo(limit, metre)
        self.grid.setPath(grid_path)
        self.plot.addItem(self.grid, ignoreBounds=True)

        self.range_ring = QtWidgets.QGraphicsPathItem()
        self.range_ring.setPen(pg.mkPen((147, 168, 190, 150), width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.plot.addItem(self.range_ring, ignoreBounds=True)

        self.scan_lines = pg.PlotCurveItem(pen=pg.mkPen(SCAN_COLOR, width=1.5))
        self.scan_points = pg.ScatterPlotItem(size=3, pen=None, brush=SCAN_COLOR)
        self.wall_lines = QtWidgets.QGraphicsPathItem()
        self.wall_lines.setPen(pg.mkPen(OBJECT_COLOR, width=2.5))
        self.hidden_lines = QtWidgets.QGraphicsPathItem()
        self.hidden_lines.setPen(pg.mkPen((255, 214, 102, 150), width=2, style=QtCore.Qt.PenStyle.DashLine))
        self.object_lines = QtWidgets.QGraphicsPathItem()
        self.object_lines.setPen(pg.mkPen(OBJECT_COLOR, width=2))
        self.trails = QtWidgets.QGraphicsPathItem()
        self.trails.setPen(pg.mkPen((103, 239, 142, 90), width=2))
        self.person_markers = pg.ScatterPlotItem(
            size=24, pen=pg.mkPen(PEOPLE_COLOR, width=2), brush=pg.mkBrush(103, 239, 142, 100))
        self.coasting_markers = pg.ScatterPlotItem(
            size=24, pen=pg.mkPen((103, 239, 142, 160), width=2, style=QtCore.Qt.PenStyle.DashLine),
            brush=pg.mkBrush(103, 239, 142, 25))
        self.sensor_marker = pg.ScatterPlotItem(x=[0], y=[0], symbol='t1', size=18, pen=None, brush='#e6f4ff')
        self.sensor_label = pg.TextItem('Sensor', color='#e6f4ff', anchor=(.5, -.35))
        for item in (self.scan_lines, self.scan_points, self.hidden_lines, self.wall_lines, self.object_lines,
                     self.trails, self.coasting_markers, self.person_markers, self.sensor_marker, self.sensor_label):
            self.plot.addItem(item, ignoreBounds=isinstance(item, QtWidgets.QGraphicsPathItem))
        radius = 5 if self.worker.mode == 'demo' else 10
        self.plot.setRange(xRange=(-radius, radius), yRange=(-1, radius * 1.3), padding=.02)
        return self.plot

    def _build_legend(self):
        widget = QtWidgets.QWidget()
        legend = QtWidgets.QHBoxLayout(widget)
        legend.setContentsMargins(0, 0, 0, 0)
        legend.setSpacing(14)
        for kind, color, text in (
            ('box', SCANNED_COLOR, 'Gescannt'),
            ('box', BACKGROUND, 'Unbekannt'),
            ('line', OBJECT_COLOR, 'Wand / Objekt'),
            ('dash', OBJECT_COLOR, 'Verdeckt'),
            ('dot', PEOPLE_COLOR, 'Person'),
        ):
            swatch = QtWidgets.QLabel()
            if kind == 'box':
                swatch.setFixedSize(12, 12)
                swatch.setStyleSheet(f'background: {color}; border: 1px solid #87929e;')
            elif kind == 'dot':
                swatch.setFixedSize(12, 12)
                swatch.setStyleSheet(f'background: {color}; border-radius: 6px;')
            else:
                swatch.setFixedSize(16, 3 if kind == 'line' else 2)
                style = 'solid' if kind == 'line' else 'dashed'
                swatch.setStyleSheet(f'border-top: 2px {style} {color};')
            entry = QtWidgets.QHBoxLayout()
            entry.setSpacing(5)
            entry.addWidget(swatch)
            entry.addWidget(QtWidgets.QLabel(text))
            legend.addLayout(entry)
        legend.addStretch()
        legend.addWidget(QtWidgets.QLabel('Raster: 1 m'))
        return widget

    def _range_field(self):
        field = QtWidgets.QLineEdit()
        field.setFixedWidth(70)
        field.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        field.setToolTip(RANGE_TOOLTIP)
        field.editingFinished.connect(lambda: self._input_changed(field))
        self.range_fields.append(field)
        return field

    def _build_settings_dialog(self):
        self.settings_dialog = QtWidgets.QDialog(self)
        self.settings_dialog.setWindowTitle('Anzeigeeinstellungen')
        options = QtWidgets.QVBoxLayout(self.settings_dialog)
        distance = QtWidgets.QHBoxLayout()
        distance.addWidget(QtWidgets.QLabel('Sichtweite'))
        self.settings_range = self._range_field()
        distance.addWidget(self.settings_range)
        distance.addWidget(QtWidgets.QLabel('m  (Zahl oder „max“)'))
        distance.addStretch()
        options.addLayout(distance)
        limits = QtWidgets.QLabel(f'Bereich {format_range(MIN_RANGE)}–{format_range(MAX_RANGE)} m · '
                                  f'maximale Reichweite des Scanners: {format_range(MAX_RANGE)} m')
        limits.setStyleSheet('color: gray;')
        options.addWidget(limits)
        self.range_message = QtWidgets.QLabel('')
        self.range_message.setStyleSheet('color: #d9534f;')
        self.range_message.setWordWrap(True)
        self.range_message.hide()
        options.addWidget(self.range_message)
        self.checkboxes = {}
        for key, (label, _) in self.layer_items.items():
            self._add_option(options, key, label, default=True)
        options.addWidget(QtWidgets.QLabel('Messpunkte an festen Linien'))
        self._add_option(options, 'under_lines', 'Punkte unter Wand- und Objektlinien anzeigen', default=False)
        self.apply_display_options()

    def _add_option(self, layout, key, label, *, default):
        checkbox = QtWidgets.QCheckBox(label)
        checkbox.setChecked(self.settings.value(key, default, type=bool))
        checkbox.toggled.connect(lambda checked: (self.settings.setValue(key, checked), self.apply_display_options()))
        layout.addWidget(checkbox)
        self.checkboxes[key] = checkbox

    def _build_shortcuts(self):
        for keys, action in (
            ('S', self.toggle_settings),
            ('R', self.reset_detection),
            ('Space', lambda: self.set_paused(not self.paused)),
            ('+', lambda: self.step_range(1)),
            ('=', lambda: self.step_range(1)),
            ('-', lambda: self.step_range(-1)),
            ('0', lambda: self.set_view_range(None)),
            ('F11', self.toggle_fullscreen),
        ):
            # Per window (main window and settings dialog), so the keys also work
            # while the settings are open; text fields still receive typed keys.
            for window in (self, self.settings_dialog):
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), window)
                shortcut.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
                shortcut.activated.connect(action)

    # ------------------------------------------------------------ actions
    def toggle_settings(self):
        if self.settings_dialog.isVisible():
            self.settings_dialog.close()
        else:
            self.settings_dialog.show()
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()

    def toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def set_paused(self, paused):
        self.paused = bool(paused)
        if self.toolbar is not None and self.pause_button.isChecked() != self.paused:
            self.pause_button.setChecked(self.paused)
        if self.toolbar is not None:
            self.pause_button.setText('Fortsetzen' if self.paused else 'Pause')
        self.refresh()

    def reset_detection(self):
        self.worker.reset()
        self.seen_ranges = None
        self.zoom_bounds = None
        self.next_zoom_at = 0.
        self.scanned_area.setPath(QtGui.QPainterPath())
        self.show_room(None)
        self.show_people([])
        self.status_message = 'Hintergrund wird neu erfasst · Scanbereich kurz freihalten'

    def step_range(self, direction):
        current = self.view_range
        if current is None:
            current = MAX_RANGE if direction > 0 else self._data_extent()
        step = .5 if current < 5 else 1. if current < 20 else 5.
        self.set_view_range(parse_range(current + direction * step) if current + direction * step >= MIN_RANGE
                            else MIN_RANGE)

    def set_view_range(self, value):
        self.view_range = value
        if self.toolbar is not None:
            self.range_slider.blockSignals(True)
            self.range_slider.setValue(int(round((value if value is not None else MAX_RANGE) * 10)))
            self.range_slider.blockSignals(False)
        for field in self.range_fields:
            field.setText(format_range(value))
            field.setProperty("invalid", False)
            field.setToolTip(RANGE_TOOLTIP)
            field.style().polish(field)
        self.range_hint.setText('Sichtweite: ' + ('max' if value is None else f'{format_range(value)} m'))
        self.show_range_message(None)
        ring = QtGui.QPainterPath()
        if value is not None:
            ring.addEllipse(QtCore.QPointF(0, 0), value, value)
        self.range_ring.setPath(ring)
        if hasattr(self, 'checkboxes'):
            self.apply_display_options()
        self.fit_now()

    def _slider_changed(self, tenths):
        self.set_view_range(None if tenths >= MAX_RANGE * 10 else tenths / 10)

    def _input_changed(self, field):
        value, message = describe_range(field.text())
        self.set_view_range(value)
        self.show_range_message(message, field)

    def show_range_message(self, message, field=None):
        """Explain a corrected/invalid range input (dialog label, tooltip, status)."""
        if field is not None:
            field.setProperty('invalid', message is not None)
            field.style().polish(field)
            field.setToolTip(message or RANGE_TOOLTIP)
        if hasattr(self, 'range_message'):
            self.range_message.setText(message or '')
            self.range_message.setVisible(message is not None)
        if message:
            self.range_hint.setText(self.range_hint.text() + f'  ({message})')

    def _manual_view(self, *_):
        self.manual_view = True

    def fit_now(self):
        self.manual_view = False
        self.zoom_bounds = None
        self.next_zoom_at = 0.
        if self.view_range is not None:
            r = self.view_range
            self.plot.setRange(xRange=(-r, r), yRange=(-.12 * r, r), padding=.04)
        elif len(self.latest_points):
            self.fit_view(self.latest_points)

    def apply_display_options(self):
        for key, (_, items) in self.layer_items.items():
            for item in items:
                item.setVisible(self.checkboxes[key].isChecked() and (key != 'range_ring' or self.view_range is not None))
        for label in self.person_labels.values():
            label.setVisible(self.checkboxes['person_ids'].isChecked())
        self.status.setVisible(self.checkboxes['status'].isChecked() and bool(self.status.text()))
        self.show_scan_points()

    # ------------------------------------------------------------ drawing
    def refresh(self):
        snap = self.worker.snapshot()
        result, scan = snap.result, snap.scan
        stale = scan is None or (not snap.finished and time.monotonic() - snap.received > STALE_SECONDS)
        if stale:
            if self.last_result is not None:
                self.scan_lines.clear()
                self.latest_points = np.empty((0, 2))
                self.show_scan_points()
                self.show_people([])
                self.people.setText('Personen: —')
                self.last_result = None
            message = 'Warte auf Messwerte …' if scan is None else 'Keine aktuellen Messwerte'
            if snap.finished:
                message = 'Aufzeichnung enthält keine gültigen Scans'
            if self.worker.mode == 'serial' and scan is None and snap.state.startswith('Verbunden'):
                message = ('Verbunden, aber keine gültigen Scans. Baudrate, Verkabelung (RS422) '
                           'und Dauerausgabe des Scanners prüfen.')
        elif not self.paused and result is not self.last_result:
            self.show_result(scan, result)
            message = self.status_message
        else:
            message = self.status_message
        if self.paused:
            message = 'Anzeige pausiert · Empfang und Erkennung laufen weiter'
        elif snap.finished and not stale:
            message = 'Ende der Aufzeichnung'
        if snap.state == 'Fehler':
            message = f'Fehler: {snap.error}'
        if self.status.text() != message:
            self.status.setText(message)
        self.status.setVisible(self.checkboxes['status'].isChecked() and bool(message))

    def show_result(self, scan, result):
        self.last_result = result
        distances = np.asarray(scan.distances)
        angles = scan.angles
        if angles is not self.scan_angles:
            self.scan_angles = angles
            self.scan_directions = np.column_stack((np.cos(angles), np.sin(angles)))
            self.seen_ranges = None
            self.ray_edges = None
        measured = (distances >= MIN_DISTANCE) & (distances <= MAX_DISTANCE)
        valid = measured if self.view_range is None else measured & (distances <= self.view_range)
        points = self.scan_directions * np.where(valid, distances, 0)[:, None]

        step = abs(angles[1] - angles[0])
        connect = surface_connections(points, distances, valid, step)
        self.scan_lines.setData(x=points[:, 0], y=points[:, 1], connect=connect)
        self.latest_points = points[valid]

        if not result.blinded:
            # Beyond the view distance a ray is still "seen" up to that distance.
            reach = np.where(measured, distances, 0)
            if self.view_range is not None:
                reach = np.minimum(reach, self.view_range)
            self.show_coverage(angles, reach)
        self.show_room(result.room)
        self.show_scan_points()
        people = [p for p in result.people
                  if self.view_range is None or np.hypot(p.x, p.y) <= self.view_range]
        self.show_people(people)
        people_text = f'Personen: {len(people)}' if result.ready else 'Personen: —'
        if self.people.text() != people_text:
            self.people.setText(people_text)

        if result.blinded:
            lockout = ' (Scanner meldet Status 0x%04x)' % result.status if result.status else ''
            self.status_message = 'Zu wenige gültige Messwerte · Fenster verdeckt oder Sperre' + lockout
        elif not result.ready:
            self.status_message = 'Hintergrund wird erfasst · Scanbereich kurz freihalten'
        else:
            self.status_message = ''

        if self.view_range is None and not self.manual_view and result.time >= self.next_zoom_at:
            on_contour = connect | np.r_[False, connect[:-1]]
            mask = valid & on_contour if np.count_nonzero(valid & on_contour) >= 8 else valid
            if np.count_nonzero(mask):
                self.fit_view(points[mask], people)
            self.next_zoom_at = result.time + ZOOM_INTERVAL

    def _data_extent(self):
        if not len(self.latest_points):
            return 10.
        return float(np.quantile(np.linalg.norm(self.latest_points, axis=1), .98))

    def fit_view(self, points, people=()):
        bounds = np.quantile(points, [.02, .98], axis=0)
        bounds[0] = np.minimum(bounds[0], -1.)
        bounds[1] = np.maximum(bounds[1], 1.)
        for person in people:
            bounds[0] = np.minimum(bounds[0], (person.x, person.y))
            bounds[1] = np.maximum(bounds[1], (person.x, person.y))
        if self.zoom_bounds is not None:
            span = self.zoom_bounds[1] - self.zoom_bounds[0]
            if np.all(np.abs(bounds - self.zoom_bounds) < np.maximum(.35, .12 * span)):
                return
        self.zoom_bounds = bounds
        self.plot.setRange(xRange=bounds[:, 0], yRange=bounds[:, 1], padding=.12)

    def show_coverage(self, angles, ranges):
        if self.seen_ranges is None or len(self.seen_ranges) != len(ranges):
            angles = np.asarray(angles)
            edges = np.r_[angles[0], (angles[:-1] + angles[1:]) / 2, angles[-1]]
            directions = np.column_stack((np.cos(edges), np.sin(edges)))
            self.ray_edges = np.stack((directions[:-1], directions[1:]), axis=1)
            self.seen_ranges = ranges.copy()
            self.coverage_range = self.view_range
        elif self.coverage_range != self.view_range:
            self.seen_ranges = ranges.copy()
            self.coverage_range = self.view_range
        elif np.any(ranges > self.seen_ranges):
            np.maximum(self.seen_ranges, ranges, out=self.seen_ranges)
        else:
            return
        self.scanned_area.setPath(area_path(self.seen_ranges, self.ray_edges))

    def show_room(self, room):
        if room is self.shown_room and getattr(self, '_room_range', None) == self.view_range:
            return
        self.shown_room = room
        self._room_range = self.view_range
        if room is None:
            walls = hidden = objects = np.empty((0, 2, 2))
            self.objects.setText('Objekte: —')
        else:
            walls = segment_array(room.segments)
            hidden = segment_array(room.hidden)
            shown_objects = [o for o in room.objects
                             if self.view_range is None or np.hypot(o.x, o.y) <= self.view_range]
            objects = object_edges(shown_objects)
            self.objects.setText(f'Objekte: {len(shown_objects)}')
        self.static_edges = np.concatenate((walls, objects)) if len(walls) + len(objects) else np.empty((0, 2, 2))
        self.wall_lines.setPath(edge_path(clip_edges(walls, self.view_range)))
        self.hidden_lines.setPath(edge_path(clip_edges(hidden, self.view_range)))
        self.object_lines.setPath(edge_path(objects))

    def show_scan_points(self):
        if not self.checkboxes['points'].isChecked():
            return
        points = self.latest_points
        if not self.checkboxes['under_lines'].isChecked() and len(self.static_edges) and len(points):
            points = points[~near_edges(points, self.static_edges, POINT_LINE_TOLERANCE)]
        self.scan_points.setData(x=points[:, 0], y=points[:, 1])

    def show_people(self, people):
        active = [p for p in people if not p.coasting]
        coasting = [p for p in people if p.coasting]
        self.person_markers.setData(x=[p.x for p in active], y=[p.y for p in active])
        self.coasting_markers.setData(x=[p.x for p in coasting], y=[p.y for p in coasting])
        trails = QtGui.QPainterPath()
        for person in people:
            trail = [(x, y) for x, y in person.trail
                     if self.view_range is None or np.hypot(x, y) <= self.view_range]
            if len(trail) > 1:
                trails.addPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in trail]))
        self.trails.setPath(trails)

        present = {p.id for p in people}
        for pid in self.person_labels.keys() - present:
            self.plot.removeItem(self.person_labels.pop(pid))
        for person in people:
            if person.id not in self.person_labels:
                label = pg.TextItem(f'P{person.id}', color=PEOPLE_COLOR, anchor=(.5, 1.5))
                self.plot.addItem(label, ignoreBounds=True)
                label.setVisible(self.checkboxes['person_ids'].isChecked())
                self.person_labels[person.id] = label
            self.person_labels[person.id].setPos(person.x, person.y)

    def closeEvent(self, event):
        self.settings_dialog.close()
        self.settings.sync()
        self.timer.stop()
        self.worker.stop()
        super().closeEvent(event)
