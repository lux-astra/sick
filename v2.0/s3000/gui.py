import time

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from .detection import MAX_DISTANCE, MIN_DISTANCE, PersonTracker
from .room import build, near_edges, object_edges, surface_runs, wall_edges


BACKGROUND = '#0b1420'
SCANNED_COLOR = '#22515b'
PEOPLE_COLOR = '#67ef8e'
OBJECT_COLOR = '#ffd666'
ZOOM_INTERVAL = .5
LINE_BLEND = .2
LINE_MAX_DELTA = .2
ROOM_LINE_DEADBAND = .05
POINT_LINE_TOLERANCE = .07


def area_path(ranges, ray_edges):
    # Each return covers its own angular slice up to the measured surface.
    # Stepping between ranges along a shared ray preserves occlusion edges.
    corners = ranges[:, None, None] * ray_edges
    vertices = [QtCore.QPointF(0, 0)]
    vertices += [QtCore.QPointF(x, y) for x, y in corners.reshape(-1, 2)]
    path = QtGui.QPainterPath()
    path.addPolygon(QtGui.QPolygonF(vertices))
    path.closeSubpath()
    return path


def edge_path(edges):
    path = QtGui.QPainterPath()
    for (x1, y1), (x2, y2) in edges:
        path.moveTo(x1, y1)
        path.lineTo(x2, y2)
    return path


class ScanWindow(QtWidgets.QWidget):
    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        self.tracker = PersonTracker(auto_relearn=False)
        self.last_scan = None
        self.shown_room = None
        self.person_labels = {}
        self.scan_note = ''
        self.ray_edges = None
        self.seen_ranges = None
        self.contour_ranges = None
        self.room_line_ranges = None
        self.wall_edges = np.empty((0, 2, 2))
        self.object_edges = np.empty((0, 2, 2))
        self.latest_points = np.empty((0, 2))
        self.zoom_bounds = None
        self.next_zoom_at = 0.

        title_suffix = {'demo': ' · Simulation', 'replay': ' · Aufzeichnung'}.get(worker.mode, '')
        self.setWindowTitle('S3000 · Umgebung' + title_suffix)
        self.resize(880, 660)
        self.setStyleSheet(f'''
            QWidget {{ background: {BACKGROUND}; color: #dce8f4; font-size: 14px; }}
            QLabel#title {{ font-size: 26px; font-weight: bold; }}
            QLabel#status {{ color: #a4b7ca; }}
            QLabel#people {{ color: {PEOPLE_COLOR}; font-weight: bold; }}
            QLabel#objects {{ color: {OBJECT_COLOR}; font-weight: bold; }}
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
        layout.addLayout(counts)

        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget(background=BACKGROUND, enableMenu=False)
        self.plot.setAspectLocked()
        self.plot.getPlotItem().hideButtons()
        self.plot.hideAxis('bottom')
        self.plot.hideAxis('left')
        self.scanned_area = QtWidgets.QGraphicsPathItem()
        self.scanned_area.setPen(pg.mkPen(None))
        self.scanned_area.setBrush(pg.mkBrush(SCANNED_COLOR))
        self.plot.addItem(self.scanned_area, ignoreBounds=True)
        grid = QtWidgets.QGraphicsPathItem()
        grid.setPen(pg.mkPen((170, 179, 190, 68), width=1))
        grid_path = QtGui.QPainterPath()
        grid_limit = int(MAX_DISTANCE)
        for metre in range(-grid_limit, grid_limit + 1):
            grid_path.moveTo(metre, -grid_limit)
            grid_path.lineTo(metre, grid_limit)
            grid_path.moveTo(-grid_limit, metre)
            grid_path.lineTo(grid_limit, metre)
        grid.setPath(grid_path)
        self.plot.addItem(grid, ignoreBounds=True)
        self.scan_lines = pg.PlotDataItem(pen=pg.mkPen('#a0aab6', width=1.5))
        self.scan_points = pg.ScatterPlotItem(size=3, pen=None, brush='#a0aab6')
        self.wall_lines = QtWidgets.QGraphicsPathItem()
        self.object_lines = QtWidgets.QGraphicsPathItem()
        for item in (self.wall_lines, self.object_lines):
            item.setPen(pg.mkPen(OBJECT_COLOR, width=2))
        self.person_markers = pg.ScatterPlotItem(
            size=24, pen=pg.mkPen(PEOPLE_COLOR, width=2),
            brush=pg.mkBrush(103, 239, 142, 100),
        )
        self.sensor_marker = pg.ScatterPlotItem(
            x=[0], y=[0], symbol='t1', size=18, pen=None, brush='#e6f4ff',
        )
        self.sensor_label = pg.TextItem('Sensor', color='#e6f4ff', anchor=(.5, -.35))
        self.sensor_label.setPos(0, 0)
        for item in (self.scan_lines, self.scan_points, self.wall_lines, self.object_lines, self.person_markers,
                     self.sensor_marker, self.sensor_label):
            self.plot.addItem(item)
        radius = 5 if worker.mode == 'demo' else 10
        self.plot.setRange(xRange=(-radius, radius), yRange=(-1, radius * 1.3), padding=.02)
        layout.addWidget(self.plot, stretch=1)

        legend_widget = QtWidgets.QWidget()
        legend = QtWidgets.QHBoxLayout(legend_widget)
        legend.setContentsMargins(0, 0, 0, 0)
        legend.setSpacing(14)
        for color, text in (
            (SCANNED_COLOR, 'Gescannt'),
            (BACKGROUND, 'Unbekannt'),
        ):
            swatch = QtWidgets.QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(f'background: {color}; border: 1px solid #87929e;')
            entry = QtWidgets.QHBoxLayout()
            entry.setSpacing(5)
            entry.addWidget(swatch)
            entry.addWidget(QtWidgets.QLabel(text))
            legend.addLayout(entry)
        legend.addStretch()
        legend.addWidget(QtWidgets.QLabel('Raster: 1 m'))
        layout.addWidget(legend_widget)

        self.status = QtWidgets.QLabel('Warte auf Messwerte …')
        self.status.setObjectName('status')
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed,
        )
        status_policy = self.status.sizePolicy()
        status_policy.setRetainSizeWhenHidden(True)
        self.status.setSizePolicy(status_policy)
        layout.addWidget(self.status)

        self.layer_items = {
            'coverage': ('Gescanntes Gebiet', (self.scanned_area,)),
            'grid': ('Meterraster', (grid,)),
            'points': ('Messpunkte', (self.scan_points,)),
            'scan_lines': ('Graue Scanlinien', (self.scan_lines,)),
            'wall_lines': ('Wandlinien', (self.wall_lines,)),
            'object_lines': ('Objektlinien', (self.object_lines,)),
            'people': ('Personenmarker', (self.person_markers,)),
            'person_ids': ('Personen-IDs', ()),
            'sensor': ('Sensormarker', (self.sensor_marker,)),
            'sensor_label': ('Sensorbeschriftung', (self.sensor_label,)),
            'counts': ('Personen- und Objektzähler', (self.people, self.objects)),
            'legend': ('Legende', (legend_widget,)),
            'title': ('Titel', (title,)),
            'status': ('Statusmeldungen', ()),
        }
        self.status_message = self.status.text()
        self.settings = QtCore.QSettings('S3000', 'ScanViewer')
        self.settings_dialog = QtWidgets.QDialog(self)
        self.settings_dialog.setWindowTitle('Anzeigeeinstellungen')
        options = QtWidgets.QVBoxLayout(self.settings_dialog)
        self.checkboxes = {}
        for key, (label, _) in self.layer_items.items():
            self.add_display_option(options, key, label, default=True)
        options.addWidget(QtWidgets.QLabel('Messpunkte an festen Linien'))
        self.add_display_option(options, 'under_lines', 'Punkte unter Wand- und Objektlinien anzeigen',
                                default=False)
        self.apply_display_options()

        self.settings_shortcut = QtGui.QShortcut(QtGui.QKeySequence('S'), self)
        self.settings_shortcut.setContext(QtCore.Qt.ShortcutContext.ApplicationShortcut)
        self.settings_shortcut.activated.connect(self.toggle_settings)
        self.reset_shortcut = QtGui.QShortcut(QtGui.QKeySequence('Ctrl+R'), self)
        self.reset_shortcut.activated.connect(self.reset_detection)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_scan)
        self.timer.start(60)
        self.worker.start()

    def add_display_option(self, layout, key, label, *, default):
        checkbox = QtWidgets.QCheckBox(label)
        checkbox.setChecked(self.settings.value(key, default, type=bool))
        checkbox.toggled.connect(lambda checked: self.save_display_option(key, checked))
        layout.addWidget(checkbox)
        self.checkboxes[key] = checkbox

    def save_display_option(self, key, checked):
        self.settings.setValue(key, checked)
        self.apply_display_options()

    def toggle_settings(self):
        if self.settings_dialog.isVisible():
            self.settings_dialog.close()
        else:
            self.settings_dialog.show()
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()

    def apply_display_options(self):
        for key, (_, items) in self.layer_items.items():
            for item in items:
                item.setVisible(self.checkboxes[key].isChecked())
        for label in self.person_labels.values():
            label.setVisible(self.checkboxes['person_ids'].isChecked())
        self.status.setVisible(self.checkboxes['status'].isChecked() and bool(self.status_message))
        self.show_scan_points()

    def update_scan(self):
        snapshot = self.worker.snapshot()
        scan = snapshot['scan']
        replay_finished = self.worker.mode == 'replay' and not self.worker.thread.is_alive()
        stale = scan is None or (
            not replay_finished and time.monotonic() - snapshot['last_scan'] > 2
        )
        if stale:
            if self.last_scan is not None:
                self.scan_lines.clear()
                self.latest_points = np.empty((0, 2))
                self.show_scan_points()
                self.contour_ranges = None
                self.show_people([], available=False)
                self.last_scan = None
            status = 'Warte auf Messwerte …' if scan is None else 'Keine aktuellen Messwerte'
            if replay_finished:
                status = 'Aufzeichnung enthält keine gültigen Scans'
        else:
            if scan is not self.last_scan:
                self.show_scan(scan, snapshot['last_scan'])
            status = 'Ende der Aufzeichnung' if replay_finished else self.scan_note

        self.status_message = snapshot['error'] or status
        if self.status_message:
            self.status.setText(self.status_message)
        self.status.setVisible(self.checkboxes['status'].isChecked() and bool(self.status_message))

    def reset_detection(self):
        self.tracker = PersonTracker(auto_relearn=False)
        self.ray_edges = None
        self.seen_ranges = None
        self.contour_ranges = None
        self.zoom_bounds = None
        self.next_zoom_at = 0.
        self.scanned_area.setPath(QtGui.QPainterPath())
        self.scan_lines.clear()
        self.latest_points = np.empty((0, 2))
        self.show_scan_points()
        self.show_room(None)
        self.show_people([], available=False)
        self.last_scan = self.worker.snapshot()['scan']
        self.scan_note = 'Hintergrund wird neu erfasst · Scanbereich kurz freihalten'
        self.update_scan()

    def show_scan(self, scan, received_at):
        distances = np.asarray(scan.distances)
        angles = np.asarray(scan.angles)
        points = np.asarray(scan.points())
        valid = (distances >= MIN_DISTANCE) & (distances <= MAX_DISTANCE)
        result = self.tracker.update(scan, received_at)
        connections = self.show_contours(angles, distances, valid, result.moving)
        self.latest_points = points[valid]
        if not result.blinded:
            self.show_coverage(angles, np.where(valid, distances, 0))
            if received_at >= self.next_zoom_at:
                # Prefer points on continuous contours over isolated returns.
                on_contour = connections | np.r_[False, connections[:-1]]
                zoom_mask = on_contour if np.count_nonzero(on_contour) >= 8 else valid
                self.fit_view(points[zoom_mask], result.people)
                self.next_zoom_at = received_at + ZOOM_INTERVAL
        available = not result.blinded and self.tracker.room is not None
        self.show_room(self.tracker.room)
        self.show_scan_points()
        self.show_people(result.people, available=available)
        self.scan_note = ''
        if result.blinded:
            self.scan_note = 'Zu wenige gültige Messwerte'
        elif not available:
            self.scan_note = 'Hintergrund wird erfasst · Scanbereich kurz freihalten'
        self.last_scan = scan

    def show_scan_points(self):
        points = self.latest_points
        if not self.checkboxes['under_lines'].isChecked():
            for key, edges in (('wall_lines', self.wall_edges), ('object_lines', self.object_edges)):
                if self.checkboxes[key].isChecked() and len(edges):
                    points = points[~near_edges(points, edges, POINT_LINE_TOLERANCE)]
        self.scan_points.setData(x=points[:, 0], y=points[:, 1])

    def show_contours(self, angles, distances, valid, moving):
        ranges = np.where(valid, distances, np.nan)
        if self.contour_ranges is not None and len(self.contour_ranges) == len(ranges):
            change = ranges - self.contour_ranges
            smooth = ~moving & (np.abs(change) <= LINE_MAX_DELTA)
            ranges[smooth] = self.contour_ranges[smooth] + LINE_BLEND * change[smooth]
        self.contour_ranges = ranges

        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        points = directions * np.where(valid, ranges, 0)[:, None]
        connections = np.zeros(len(ranges), dtype=bool)
        for run in surface_runs(points, ranges, valid, angles[1] - angles[0]):
            connections[run[:-1]] = True
        self.scan_lines.setData(x=points[:, 0], y=points[:, 1], connect=connections)
        return connections

    def fit_view(self, points, people):
        bounds = np.quantile(points, [.02, .98], axis=0)
        bounds[0] = np.minimum(bounds[0], -1.)
        bounds[1] = np.maximum(bounds[1], 1.)
        for person in people:
            position = (person.x, person.y)
            bounds[0] = np.minimum(bounds[0], position)
            bounds[1] = np.maximum(bounds[1], position)

        if self.zoom_bounds is not None:
            span = self.zoom_bounds[1] - self.zoom_bounds[0]
            margin = np.maximum(.35, .12 * span)
            if np.all(np.abs(bounds - self.zoom_bounds) < margin):
                return
        self.zoom_bounds = bounds
        self.plot.setRange(xRange=bounds[:, 0], yRange=bounds[:, 1], padding=.12)

    def show_coverage(self, angles, ranges):
        if self.seen_ranges is None or len(self.seen_ranges) != len(ranges):
            edges = np.r_[angles[0], (angles[:-1] + angles[1:]) / 2, angles[-1]]
            directions = np.column_stack((np.cos(edges), np.sin(edges)))
            self.ray_edges = np.stack((directions[:-1], directions[1:]), axis=1)
            self.seen_ranges = ranges.copy()
        elif np.any(ranges > self.seen_ranges):
            np.maximum(self.seen_ranges, ranges, out=self.seen_ranges)
        else:
            return
        self.scanned_area.setPath(area_path(self.seen_ranges, self.ray_edges))

    def show_room(self, room):
        if room is self.shown_room:
            return
        self.shown_room = room
        if room is None:
            self.room_line_ranges = None
        else:
            ranges = self.tracker.room_reference
            previous = self.room_line_ranges
            if previous is not None and previous.shape == ranges.shape:
                unchanged = np.isclose(ranges, previous, rtol=0, atol=ROOM_LINE_DEADBAND)
                if np.all(unchanged):
                    return
                ranges = np.where(unchanged, previous, ranges)
                room = build(ranges, self.tracker.angles, self.tracker.blocked_fraction)
            self.room_line_ranges = ranges.copy()

        self.wall_edges = wall_edges(room.segments if room is not None else [], join_corners=True)
        self.object_edges = object_edges(room.objects if room is not None else [])
        self.wall_lines.setPath(edge_path(self.wall_edges))
        self.object_lines.setPath(edge_path(self.object_edges))
        self.objects.setText(f'Objekte: {len(room.objects)}' if room is not None else 'Objekte: —')

    def show_people(self, people, *, available):
        self.person_markers.setData(x=[person.x for person in people], y=[person.y for person in people])
        present = {person.id for person in people}
        for person_id in self.person_labels.keys() - present:
            self.plot.removeItem(self.person_labels.pop(person_id))
        for person in people:
            if person.id not in self.person_labels:
                label = pg.TextItem(f'P{person.id}', color=PEOPLE_COLOR, anchor=(.5, 1.5))
                self.plot.addItem(label, ignoreBounds=True)
                label.setVisible(self.checkboxes['person_ids'].isChecked())
                self.person_labels[person.id] = label
            self.person_labels[person.id].setPos(person.x, person.y)
        self.people.setText(f'Personen: {len(people)}' if available else 'Personen: —')

    def closeEvent(self, event):
        self.settings_dialog.close()
        self.settings.sync()
        self.timer.stop()
        self.worker.stop()
        super().closeEvent(event)
