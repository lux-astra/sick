"""Static room model from the learned background of a fixed scanner.

Input is the per-ray background range (inf = unknown / no return). Output is
what a fixed 2D scanner can actually see of the room in its scan plane:

* walls and other straight surfaces as line segments (split-and-merge, then a
  total-least-squares fit per segment),
* small static objects (table/chair legs, posts) as circles,
* blind sectors: rays that are permanently blocked right at the window,
* the visibility polygon: scanner origin plus the background point of every
  ray. Everything outside it (behind obstacles, outside the field of view,
  in blind sectors) cannot be reached by the scanner.

Everything is in scanner coordinates (metres). Parts of the room hidden behind
other objects are simply not in the model; a single fixed scanner cannot know them.
"""
from dataclasses import dataclass, field

import numpy as np


BREAK_DISTANCE = .25          # m, gap between neighbouring points that ends a surface
BREAK_ANGULAR_FACTOR = 4.     # larger gaps allowed at long range
SPLIT_TOLERANCE = .04         # m, max point-to-line distance ...
SPLIT_RELATIVE = .01          # ... plus this per metre of range
MIN_SEGMENT_POINTS = 5
MIN_SEGMENT_LENGTH = .25      # m
MERGE_ANGLE = np.radians(6)
MERGE_GAP = .3                # m between segment ends
MAX_OBJECT_SIZE = .5          # m, leftovers up to this size become small objects
MIN_OBJECT_POINTS = 3
MIN_OBJECT_RANGE = .3         # m, nearer leftovers are clutter on/at the window
NO_RETURN_RANGE = 49.         # m, rays without any return see this far
BLIND_RANGE = .12             # m, blind rays see (almost) nothing
BLIND_FRACTION = .9           # share of blocked readings that marks a ray as blind
MIN_BLIND_RAYS = 3
BLIND_GAP_RAYS = 3            # short gaps inside a blind sector are bridged


@dataclass
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    points: int

    @property
    def length(self):
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def direction(self):
        return np.arctan2(self.y2 - self.y1, self.x2 - self.x1)


@dataclass
class StaticObject:
    x: float
    y: float
    radius: float


@dataclass
class RoomModel:
    segments: list[Segment] = field(default_factory=list)
    objects: list[StaticObject] = field(default_factory=list)
    blind_sectors: list[tuple[float, float]] = field(default_factory=list)   # angle start/end (rad)
    edge_rays: np.ndarray | None = None   # rays at a depth discontinuity of the background
    visibility: np.ndarray | None = None  # polygon (N x 2): origin, then one point per ray

    @property
    def wall_length(self):
        return sum(s.length for s in self.segments)


def build(reference, angles, blocked_fraction=None):
    reference = np.asarray(reference, dtype=float)
    angles = np.asarray(angles, dtype=float)
    known = np.isfinite(reference)
    points = np.column_stack((np.cos(angles), np.sin(angles))) * np.where(known, reference, 0)[:, None]
    step = abs(angles[1] - angles[0]) if len(angles) > 1 else 0.

    runs = _surface_runs(points, reference, known, step)
    model = RoomModel(edge_rays=_edge_rays(runs, len(reference)))
    for run in runs:
        pieces = _split(points, run)
        leftovers = []
        for piece in pieces:
            segment = _fit(points[piece])
            if segment is None:
                leftovers.append(piece)
            else:
                model.segments.append(segment)
        for piece in leftovers:
            _add_object(model, points[piece])
    model.segments = _merge(model.segments)
    blind = np.zeros(len(reference), dtype=bool)
    if blocked_fraction is not None:
        blind = np.asarray(blocked_fraction) >= BLIND_FRACTION
        model.blind_sectors = _blind_sectors(np.asarray(blocked_fraction), angles)
    reach = np.where(blind, BLIND_RANGE, np.where(known, reference, NO_RETURN_RANGE))
    outline = np.column_stack((np.cos(angles), np.sin(angles))) * reach[:, None]
    model.visibility = np.vstack(([0., 0.], outline, [0., 0.]))
    return model


def _surface_runs(points, reference, known, step):
    """Consecutive known rays whose points are close: one physical surface each."""
    runs, current = [], []
    for i in range(len(reference)):
        if not known[i]:
            if current: runs.append(current); current = []
            continue
        if current:
            j = current[-1]
            limit = max(BREAK_DISTANCE, BREAK_ANGULAR_FACTOR * reference[i] * step)
            if np.linalg.norm(points[i] - points[j]) > limit:
                runs.append(current); current = []
        current.append(i)
    if current:
        runs.append(current)
    return [np.asarray(r) for r in runs]


def _edge_rays(runs, n):
    """First/last rays of each surface: the beam grazes an edge and flips between depths."""
    edges = np.zeros(n, dtype=bool)
    for run in runs:
        for ray in (run[0], run[-1]):
            edges[max(0, ray - 1):ray + 2] = True
    return edges


def _split(points, run):
    """Recursive split at the point farthest from the chord (iterative end-point fit)."""
    stack, result = [run], []
    while stack:
        rays = stack.pop()
        if len(rays) < 3:
            result.append(rays); continue
        a, b = points[rays[0]], points[rays[-1]]
        chord = b - a
        length = np.linalg.norm(chord)
        rel = points[rays] - a
        if length < 1e-9:
            dist = np.linalg.norm(rel, axis=1)
        else:
            dist = np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / length
        worst = int(np.argmax(dist))
        rng = np.linalg.norm(points[rays[worst]])
        if dist[worst] > SPLIT_TOLERANCE + SPLIT_RELATIVE * rng and 0 < worst < len(rays) - 1:
            stack.append(rays[worst:]); stack.append(rays[:worst + 1])
        else:
            result.append(rays)
    return sorted(result, key=lambda r: r[0])


def _fit(pts):
    """Total-least-squares line through pts, clipped to the outermost points."""
    if len(pts) < MIN_SEGMENT_POINTS:
        return None
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre)
    direction = vt[0]
    t = (pts - centre) @ direction
    p1, p2 = centre + t.min() * direction, centre + t.max() * direction
    if np.linalg.norm(p2 - p1) < MIN_SEGMENT_LENGTH:
        return None
    return Segment(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), len(pts))


def _merge(segments):
    """Join neighbouring, nearly collinear segments (one wall split by noise)."""
    merged = []
    for seg in segments:
        if merged:
            prev = merged[-1]
            diff = abs((seg.direction - prev.direction + np.pi / 2) % np.pi - np.pi / 2)
            gap = np.hypot(seg.x1 - prev.x2, seg.y1 - prev.y2)
            if diff < MERGE_ANGLE and gap < MERGE_GAP:
                pts = np.array([[prev.x1, prev.y1], [prev.x2, prev.y2], [seg.x1, seg.y1], [seg.x2, seg.y2]])
                weights = np.array([prev.points, prev.points, seg.points, seg.points], dtype=float)
                centre = np.average(pts, axis=0, weights=weights)
                _, _, vt = np.linalg.svd((pts - centre) * np.sqrt(weights)[:, None])
                t = (pts - centre) @ vt[0]
                p1, p2 = centre + t.min() * vt[0], centre + t.max() * vt[0]
                merged[-1] = Segment(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), prev.points + seg.points)
                continue
        merged.append(seg)
    return merged


def _add_object(model, pts):
    if len(pts) < MIN_OBJECT_POINTS:
        return
    centre = pts.mean(axis=0)
    radius = float(max(np.max(np.linalg.norm(pts - centre, axis=1)), .05))
    if 2 * radius <= MAX_OBJECT_SIZE and np.linalg.norm(centre) >= MIN_OBJECT_RANGE:
        model.objects.append(StaticObject(float(centre[0]), float(centre[1]), radius))


def _blind_sectors(blocked_fraction, angles):
    blind = blocked_fraction >= BLIND_FRACTION
    # Bridge short gaps: a few rays that sometimes answer do not split a blind sector.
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
