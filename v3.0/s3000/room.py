"""Static room model from the learned background of a fixed scanner.

From the per-ray background ranges this derives what a fixed 2D scanner can
know about the room in its scan plane:

* walls as straight segments (split-and-merge, total-least-squares fit),
* corners: neighbouring walls are extended to their intersection,
* hidden wall parts: two collinear wall pieces separated by a stretch the
  scanner cannot see (something stands in front) are bridged by a dashed line,
* small static objects: round posts as fitted circles, anything else as its
  measured outline,
* blind sectors: rays permanently blocked right at the window.

Lines stay put between rebuilds unless the background really changed, so the
drawing does not flicker. Coordinates are scanner coordinates in metres.
"""
from dataclasses import dataclass, field

import numpy as np


BREAK_DISTANCE = .2           # m between neighbouring points that ends a surface
BREAK_ANGULAR_FACTOR = 4.     # larger gaps allowed at long range
SPLIT_TOLERANCE = .035        # m, max point-to-line distance ...
SPLIT_RELATIVE = .008         # ... plus this per metre of range
MIN_SEGMENT_POINTS = 5
MIN_SEGMENT_LENGTH = .3       # m
MERGE_ANGLE = np.radians(5)
MERGE_GAP = .3                # m between neighbouring segment ends
BRIDGE_ANGLE = np.radians(4)
BRIDGE_OFFSET = .08           # m, collinear pieces may be this far off each other's line
MAX_BRIDGE = 3.               # m of hidden wall that may be bridged
CORNER_MIN_ANGLE = np.radians(35)
CORNER_REACH = .6             # m a wall may be extended towards a corner
CORNER_SOLID = .15            # m, shorter extensions are drawn solid
MIN_CORNER_WALL = .5          # m
MAX_OBJECT_SIZE = .6          # m
MIN_OBJECT_POINTS = 3
MIN_OBJECT_RANGE = .3         # m, nearer leftovers are clutter at the window
ROUND_RESIDUAL = .012         # m, circle fit quality for round posts
ROUND_MAX_RADIUS = .25        # m, posts and table legs; larger arcs are clutter
ROUND_MIN_ARC = np.radians(70)  # visible part of the circumference
HIDDEN_TOLERANCE = .1         # m
STABLE_SHIFT = .05            # m, smaller endpoint changes keep the previous line
NO_RETURN_RANGE = 49.
BLIND_RANGE = .12
BLIND_FRACTION = .9
MIN_BLIND_RAYS = 3
BLIND_GAP_RAYS = 3


@dataclass
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    points: int = 0

    @property
    def start(self):
        return np.array([self.x1, self.y1])

    @property
    def end(self):
        return np.array([self.x2, self.y2])

    @property
    def length(self):
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def direction(self):
        d = self.end - self.start
        return d / max(np.linalg.norm(d), 1e-12)

    @classmethod
    def between(cls, a, b, points=0):
        return cls(float(a[0]), float(a[1]), float(b[0]), float(b[1]), points)


@dataclass
class StaticObject:
    x: float
    y: float
    radius: float
    contour: np.ndarray
    round: bool = False


@dataclass
class RoomModel:
    segments: list[Segment] = field(default_factory=list)
    hidden: list[Segment] = field(default_factory=list)      # dashed: wall continues behind something
    objects: list[StaticObject] = field(default_factory=list)
    blind_sectors: list[tuple[float, float]] = field(default_factory=list)
    reach: np.ndarray | None = None       # visible range per ray (for the coverage area)

    @property
    def wall_length(self):
        return sum(s.length for s in self.segments)


def ray_points(ranges, angles):
    return np.column_stack((np.cos(angles), np.sin(angles))) * np.where(np.isfinite(ranges), ranges, 0)[:, None]


def build(reference, angles, blocked_fraction=None, previous=None):
    reference = np.asarray(reference, dtype=float)
    angles = np.asarray(angles, dtype=float)
    known = np.isfinite(reference)
    points = ray_points(reference, angles)
    step = abs(angles[1] - angles[0]) if len(angles) > 1 else 0.

    model = RoomModel()
    for run in surface_runs(points, reference, known, step):
        pts = points[run]
        if np.linalg.norm(pts[-1] - pts[0]) <= MAX_OBJECT_SIZE and _fit(pts) is None:
            _add_object(model, pts)          # a small surface is one object, never split
            continue
        for piece in _split(points, run):
            segment = _fit(points[piece])
            if segment is not None:
                model.segments.append(segment)
            else:
                _add_object(model, points[piece])
    model.segments = _merge_neighbours(model.segments)
    hidden = _Visibility(reference, angles)
    model.hidden = _bridge(model.segments, hidden)
    model.hidden += _corners(model.segments, hidden)
    if previous is not None:
        model.segments = _stabilise(model.segments, previous.segments)

    blind = np.zeros(len(reference), dtype=bool)
    if blocked_fraction is not None:
        blind = np.asarray(blocked_fraction) >= BLIND_FRACTION
        model.blind_sectors = _blind_sectors(np.asarray(blocked_fraction), angles)
    model.reach = np.where(blind, BLIND_RANGE, np.where(known, reference, NO_RETURN_RANGE))
    return model


def surface_connections(points, ranges, known, step):
    """Whether each ray connects to the next ray on the same surface."""
    connections = np.zeros(len(ranges), dtype=bool)
    delta = np.diff(points, axis=0)
    gap = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
    limit = np.maximum(BREAK_DISTANCE, BREAK_ANGULAR_FACTOR * ranges[1:] * step)
    connections[:-1] = known[:-1] & known[1:] & (gap <= limit)
    return connections


def surface_runs(points, ranges, known, step):
    """Consecutive known rays whose points are close together: one surface each."""
    if not len(known):
        return []
    connections = surface_connections(points, ranges, known, step)
    starts = np.flatnonzero(known & ~np.r_[False, connections[:-1]])
    ends = np.flatnonzero(known & ~connections) + 1
    return [np.arange(start, end) for start, end in zip(starts, ends)]


def segment_array(segments):
    return np.array([((s.x1, s.y1), (s.x2, s.y2)) for s in segments], dtype=float).reshape(-1, 2, 2)


def object_edges(objects):
    edges = []
    for obj in objects:
        if obj.round:
            t = np.linspace(0, 2 * np.pi, 25)
            ring = np.column_stack((obj.x + obj.radius * np.cos(t), obj.y + obj.radius * np.sin(t)))
        else:
            ring = obj.contour
        edges.append(np.stack((ring[:-1], ring[1:]), axis=1))
    return np.concatenate(edges) if edges else np.empty((0, 2, 2))


def near_edges(points, edges, tolerance):
    """True for points within tolerance of any finite segment."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(edges) or not len(points):
        return np.zeros(len(points), dtype=bool)
    near = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0, None], points[:, 1, None]
    # Bound temporary arrays even when the room has many small contour edges.
    for start in range(0, len(edges), 32):
        a, b = edges[start:start + 32].transpose(1, 0, 2)
        dx, dy = (b - a).T
        px = x - a[:, 0]
        py = y - a[:, 1]
        length_sq = np.maximum(dx ** 2 + dy ** 2, 1e-12)
        projection = np.clip((px * dx + py * dy) / length_sq, 0, 1)
        distance_sq = (px - projection * dx) ** 2 + (py - projection * dy) ** 2
        near |= np.any(distance_sq <= tolerance ** 2, axis=1)
        if near.all():
            break
    return near


class _Visibility:
    """Is a point hidden from the scanner (behind a nearer surface or outside the field)?"""

    def __init__(self, reference, angles):
        self.reference = reference
        self.angles = angles

    def hidden(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        angle = np.arctan2(points[:, 1], points[:, 0])
        angle = np.where(angle < self.angles[0] - 1e-9, angle + 2 * np.pi, angle)
        outside = (angle < self.angles[0]) | (angle > self.angles[-1])
        index = np.clip(np.searchsorted(self.angles, angle), 0, len(self.angles) - 1)
        reference = self.reference[index]
        distance = np.linalg.norm(points, axis=1)
        behind = np.isfinite(reference) & (distance > reference + HIDDEN_TOLERANCE)
        return outside | behind


def _split(points, run):
    """Iterative end-point fit: split at the point farthest from the chord."""
    stack, result = [run], []
    while stack:
        rays = stack.pop()
        if len(rays) < 3:
            result.append(rays)
            continue
        a, b = points[rays[0]], points[rays[-1]]
        chord = b - a
        length = np.linalg.norm(chord)
        rel = points[rays] - a
        dist = np.linalg.norm(rel, axis=1) if length < 1e-9 else \
            np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / length
        worst = int(np.argmax(dist))
        limit = SPLIT_TOLERANCE + SPLIT_RELATIVE * np.linalg.norm(points[rays[worst]])
        if dist[worst] > limit and 0 < worst < len(rays) - 1:
            stack.append(rays[worst:])
            stack.append(rays[:worst + 1])
        else:
            result.append(rays)
    return sorted(result, key=lambda r: r[0])


def _line_fit(pts, weights=None):
    centre = np.average(pts, axis=0, weights=weights)
    centred = pts - centre
    if weights is not None:
        centred = centred * np.sqrt(weights)[:, None]
    _, _, vt = np.linalg.svd(centred)
    direction = vt[0]
    if direction @ (pts[-1] - pts[0]) < 0:
        direction = -direction
    return centre, direction


def _fit(pts):
    if len(pts) < MIN_SEGMENT_POINTS:
        return None
    centre, direction = _line_fit(pts)
    t = (pts - centre) @ direction
    if t.max() - t.min() < MIN_SEGMENT_LENGTH:
        return None
    return Segment.between(centre + t.min() * direction, centre + t.max() * direction, len(pts))


def _angle_between(a, b):
    return float(np.arccos(np.clip(abs(a @ b), 0, 1)))


def _merge_two(a, b):
    pts = np.array([a.start, a.end, b.start, b.end])
    weights = np.array([a.points, a.points, b.points, b.points], dtype=float) + 1
    centre, direction = _line_fit(pts, weights)
    t = (pts - centre) @ direction
    return Segment.between(centre + t.min() * direction, centre + t.max() * direction, a.points + b.points)


def _merge_neighbours(segments):
    merged = []
    for seg in segments:
        if merged:
            prev = merged[-1]
            if _angle_between(prev.direction, seg.direction) < MERGE_ANGLE and \
                    np.linalg.norm(seg.start - prev.end) < MERGE_GAP:
                merged[-1] = _merge_two(prev, seg)
                continue
        merged.append(seg)
    return merged


def _offset(point, segment):
    rel = point - segment.start
    d = segment.direction
    return abs(rel[0] * d[1] - rel[1] * d[0])


def _hidden_stretch(a, b, visibility, step=.1):
    n = max(2, int(np.linalg.norm(b - a) / step))
    samples = a + np.linspace(0, 1, n + 2)[1:-1, None] * (b - a)
    return bool(np.all(visibility.hidden(samples)))


def _bridge(segments, visibility):
    """Dashed continuation between collinear wall pieces across a hidden stretch."""
    bridges = []
    for i, a in enumerate(segments):
        for b in segments[i + 1:]:
            if _angle_between(a.direction, b.direction) > BRIDGE_ANGLE:
                continue
            if max(_offset(b.start, a), _offset(b.end, a), _offset(a.start, b), _offset(a.end, b)) > BRIDGE_OFFSET:
                continue
            ends = [(np.linalg.norm(p - q), p, q) for p in (a.start, a.end) for q in (b.start, b.end)]
            gap, p, q = min(ends, key=lambda e: e[0])
            if gap < MERGE_GAP or gap > MAX_BRIDGE:
                continue
            # The other ends must lie outside the gap (pieces side by side, not overlapping).
            if _hidden_stretch(p, q, visibility):
                bridges.append(Segment.between(p, q))
    return bridges


def _corners(segments, visibility):
    """Extend neighbouring walls to their intersection; hidden extensions are dashed."""
    hidden = []
    for a, b in zip(segments[:-1], segments[1:]):
        if min(a.length, b.length) < MIN_CORNER_WALL:
            continue
        if _angle_between(a.direction, b.direction) < CORNER_MIN_ANGLE:
            continue
        matrix = np.column_stack((a.direction, -b.direction))
        if abs(np.linalg.det(matrix)) < 1e-6:
            continue
        s, _ = np.linalg.solve(matrix, b.start - a.start)
        corner = a.start + s * a.direction
        reach_a = np.linalg.norm(corner - a.end)
        reach_b = np.linalg.norm(corner - b.start)
        if max(reach_a, reach_b) > CORNER_REACH:
            continue
        # Only extend outward (the corner lies beyond a's end and before b's start).
        if (corner - a.end) @ a.direction < -1e-6 or (b.start - corner) @ b.direction < -1e-6:
            continue
        for segment, attr, reach in ((a, 'end', reach_a), (b, 'start', reach_b)):
            if reach <= CORNER_SOLID:
                if attr == 'end':
                    segment.x2, segment.y2 = map(float, corner)
                else:
                    segment.x1, segment.y1 = map(float, corner)
            else:
                origin = getattr(segment, attr)
                if _hidden_stretch(origin, corner, visibility):
                    hidden.append(Segment.between(origin, corner))
    return hidden


def _stabilise(segments, previous):
    """Keep the previous line when a rebuilt segment only moved by noise."""
    stable = []
    for seg in segments:
        keep = seg
        for old in previous:
            if _angle_between(seg.direction, old.direction) > MERGE_ANGLE:
                continue
            if max(np.linalg.norm(seg.start - old.start), np.linalg.norm(seg.end - old.end)) <= STABLE_SHIFT:
                keep = old
                break
        stable.append(keep)
    return stable


def _add_object(model, pts):
    if len(pts) < MIN_OBJECT_POINTS:
        return
    centre = pts.mean(axis=0)
    size = float(np.max(np.linalg.norm(pts - centre, axis=1)))
    if 2 * size > MAX_OBJECT_SIZE or np.linalg.norm(centre) < MIN_OBJECT_RANGE:
        return
    circle = _circle_fit(pts)
    if circle is not None:
        (cx, cy), radius = circle
        model.objects.append(StaticObject(cx, cy, radius, pts, round=True))
    else:
        model.objects.append(StaticObject(float(centre[0]), float(centre[1]), max(size, .05), pts))


def _circle_fit(pts):
    """Round post: points on a circle whose centre lies behind them (seen from the scanner)."""
    if len(pts) < 4:
        return None
    fit = np.column_stack((2 * pts, np.ones(len(pts))))
    (cx, cy, c), *_ = np.linalg.lstsq(fit, np.sum(pts ** 2, axis=1), rcond=None)
    radius_sq = c + cx ** 2 + cy ** 2
    if radius_sq <= 0:
        return None
    radius = float(np.sqrt(radius_sq))
    residual = np.std(np.linalg.norm(pts - (cx, cy), axis=1))
    behind = np.linalg.norm((cx, cy)) > np.linalg.norm(pts.mean(axis=0))
    around = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
    arc = np.ptp(around)
    if not (.025 <= radius <= ROUND_MAX_RADIUS) or residual > ROUND_RESIDUAL or not behind or arc < ROUND_MIN_ARC:
        return None
    return (float(cx), float(cy)), radius


def _blind_sectors(blocked_fraction, angles):
    blind = blocked_fraction >= BLIND_FRACTION
    idx = np.flatnonzero(blind)
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= BLIND_GAP_RAYS + 1:
            blind[a:b] = True
    sectors, start = [], None
    for i, flag in enumerate(np.append(blind, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= MIN_BLIND_RAYS:
                sectors.append((float(angles[start]), float(angles[i - 1])))
            start = None
    return sectors
