"""Person detection: adaptive per-ray background, geometric clustering, tracking.

Pipeline per scan:
1. Reject blinded scans (almost no valid ranges, e.g. lockout with all rays at 0.05 m).
2. Compare every ray with its learned background range. Rays that read nearer
   than the background (beyond the per-ray noise tolerance) are foreground.
3. Group foreground points by Cartesian distance, then pair leg-sized
   clusters that lie close together into one person candidate.
4. Associate candidates with constant-velocity tracks. A track counts as a
   person (green) only after repeated hits and real displacement, so static
   clutter and single-scan noise stay grey.
5. Keep the background current: surfaces that reappear farther away replace it
   quickly; new static objects are absorbed slowly, except under a person track.
6. Derive a room model (walls as lines, small static objects, blind sectors,
   visibility polygon) from the background, see room.py. Rays at depth edges
   of the background accept either neighbouring surface, which removes most
   flicker noise. If most of the scene changes at once, the scanner was moved
   or rotated and everything is relearned.

The previous reference-sector detector is kept in detection_legacy.py.
"""
from dataclasses import dataclass, field
import itertools
import warnings

import numpy as np

from . import room as room_model


MIN_DISTANCE = .12
MAX_DISTANCE = 49.

# Scan validity
MIN_VALID_FRACTION = .2          # below this the scanner is blinded / in lockout

# Background model
WARMUP_SCANS = 8
WARMUP_SECONDS = .5
BASE_TOLERANCE = .08             # m
RELATIVE_TOLERANCE = .02         # per metre of range
NOISE_FACTOR = 3.
BACKGROUND_RATE = .05            # EMA for matching rays
FARTHER_PROMOTE_SCANS = 3        # surface removed -> farther range becomes background
NO_RETURN_PROMOTE_SCANS = 15     # background vanished into "no return"
ABSORB_SECONDS = 10.             # static new object -> background
BLOCKED_RATE = .02               # EMA for the per-ray share of blocked readings
ROOM_REFRESH_SECONDS = 5.
SCENE_CHANGE_FRACTION = .5       # share of known rays that disagree with the background ...
SCENE_CHANGE_SECONDS = 1.        # ... for this long -> scanner moved, relearn

# Clustering
JOIN_DISTANCE = .25              # m between neighbouring points of one cluster
JOIN_ANGULAR_FACTOR = 2.5        # allow larger gaps at long range
MAX_RAY_GAP = 3                  # rays that may be missing inside a cluster
MIN_CLUSTER_POINTS = 2           # at long range, where a leg spans only a few rays
MIN_CLOSE_CLUSTER_POINTS = 3     # within CLOSE_RANGE
CLOSE_RANGE = 4.                 # m
MAX_PERSON_WIDTH = 1.3           # m, wider foreground is not a single person
LEG_PAIR_DISTANCE = .6           # m between leg centroids
MIN_PERSON_RANGE = .35           # nearer foreground is a hand/dirt on the window, not a person

# Tracking
GATE_DISTANCE = .8               # m
MAX_SPEED = 3.                   # m/s
ALPHA, BETA = .6, .25
CONFIRM_HITS = 4
CONFIRM_TRAVEL = .4              # m net displacement from where the track appeared
STILL_TRAVEL = .2                # m movement that resets the 'standing still' timer
LOST_SECONDS = .6
STILL_PERSON_SECONDS = 60.       # a confirmed track that has not moved this long is released


@dataclass
class Person:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    width: float

    @property
    def speed(self):
        return float(np.hypot(self.vx, self.vy))


@dataclass
class ScanHighlights:
    stationary: np.ndarray
    moving: np.ndarray
    sectors: list[tuple[float, float, float]]
    people: list[Person] = field(default_factory=list)
    blinded: bool = False


@dataclass
class _Cluster:
    rays: np.ndarray
    centroid: np.ndarray
    width: float


@dataclass
class _Track:
    id: int
    pos: np.ndarray
    vel: np.ndarray
    origin: np.ndarray               # where the track appeared
    anchor: np.ndarray               # last position at which it counted as moving
    last_seen: float
    last_moved: float
    hits: int = 1
    confirmed: bool = False
    width: float = 0.
    rays: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))


class PersonTracker:
    """Detect and track people in S3000 distance scans."""

    def __init__(self, relearns=0):
        self.relearns = relearns     # automatic relearns after the scanner moved
        self.room = None             # room.RoomModel, available after warm-up
        self.room_at = None
        self.room_reference = None   # background snapshot the room was built from
        self.blocked_fraction = None
        self.scene_change_since = None
        self.reference = None        # learned background range per ray, inf = no return
        self.noise = None
        self.angles = None
        self.warmup = []
        self.warmup_started = None
        self.farther_count = None
        self.near_since = None
        self.tracks = []
        self.ids = itertools.count(1)
        self.last_at = None
        self.missing_count = 0       # foreground rays in the last scan
        self.cluster_count = 0       # person candidates in the last scan
        self.blinded_scans = 0

    # ------------------------------------------------------------------ API
    def update(self, scan, received_at):
        distances = np.asarray(scan.distances, dtype=float)
        n = len(distances)
        empty = np.zeros(n, dtype=bool)
        if self.angles is not None and len(self.angles) != n:
            self.__init__()
        if self.angles is None:
            self.angles = np.asarray(scan.angles, dtype=float)

        valid = (distances >= MIN_DISTANCE) & (distances <= MAX_DISTANCE)
        if np.mean(valid) < MIN_VALID_FRACTION:
            # Never learn from or track on a blinded scan.
            self.blinded_scans += 1
            self.missing_count = self.cluster_count = 0
            return ScanHighlights(empty, empty.copy(), [], [], blinded=True)
        # Readings below MIN_DISTANCE mean the window is blocked (hand, dirt):
        # the background behind it is unknown, not gone.
        blocked = distances < MIN_DISTANCE
        ranges = np.where(valid, distances, np.inf)

        if self.reference is None:
            self._warm_up(np.where(blocked, np.nan, ranges), received_at)
            if self.reference is not None:
                self._rebuild_room(received_at)
            return ScanHighlights(empty, empty.copy(), [])

        self.blocked_fraction += BLOCKED_RATE * (blocked - self.blocked_fraction)
        dt = received_at - self.last_at if self.last_at is not None else 0.
        self.last_at = received_at

        foreground, stationary = self._classify(ranges, valid, blocked, received_at)
        if self._scene_changed(ranges, valid, received_at):
            self.__init__(self.relearns + 1)
            self.angles = np.asarray(scan.angles, dtype=float)
            return ScanHighlights(empty, empty.copy(), [])
        points = np.column_stack((np.cos(self.angles), np.sin(self.angles))) * np.where(valid, distances, 0)[:, None]
        candidates = self._person_candidates(foreground, points, distances)
        self.missing_count = int(np.count_nonzero(foreground))
        self.cluster_count = len(candidates)
        self._track(candidates, received_at, dt)
        self._absorb(ranges, foreground, received_at)
        if received_at - self.room_at >= ROOM_REFRESH_SECONDS and self.scene_change_since is None:
            self._rebuild_room(received_at)

        moving = empty.copy()
        people, sectors = [], []
        for track in self.tracks:
            if not track.confirmed or track.last_seen != received_at:
                continue
            moving[track.rays] = True
            people.append(Person(track.id, float(track.pos[0]), float(track.pos[1]),
                                 float(track.vel[0]), float(track.vel[1]), track.width))
            behind = self.reference[track.rays]
            behind = behind[np.isfinite(behind)]
            radius = float(behind.max()) if len(behind) else float(np.linalg.norm(track.pos)) + .5
            sectors.append((float(self.angles[track.rays.min()]), float(self.angles[track.rays.max()]), radius))
        return ScanHighlights(stationary, moving, sectors, people)

    # ------------------------------------------------------- background
    def _warm_up(self, ranges, received_at):
        if self.warmup_started is None:
            self.warmup_started = received_at
        self.warmup.append(ranges)
        if len(self.warmup) < WARMUP_SCANS or received_at - self.warmup_started < WARMUP_SECONDS:
            return
        stack = np.array(self.warmup)
        # People only ever shorten a range, so a high percentile finds the
        # background even if someone walks through during warm-up.
        finite = np.where(np.isfinite(stack), stack, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            reference = np.nanpercentile(stack, 75, axis=0, method='higher')
            noise = np.nanmedian(np.abs(finite - np.nanmedian(finite, axis=0)), axis=0)
        # Always blocked or never answered: unknown until a valid range shows up.
        self.reference = np.where(np.isnan(reference), np.inf, reference)
        self.blocked_fraction = np.mean(np.isnan(stack), axis=0)
        self.noise = np.nan_to_num(noise, nan=0.)
        n = len(ranges)
        self.farther_count = np.zeros(n, dtype=int)
        self.near_since = np.full(n, np.nan)
        self.warmup.clear()
        self.last_at = received_at

    def _rebuild_room(self, now):
        self.room = room_model.build(self.reference, self.angles, self.blocked_fraction)
        self.room_reference = self.reference.copy()
        self.room_at = now

    def _scene_changed(self, ranges, valid, now):
        # Compare with the snapshot, not the live background: the live one adapts
        # within a few scans and would hide a rotation before it is confirmed.
        known = valid & np.isfinite(self.room_reference)
        tolerance = self._tolerance()
        with np.errstate(invalid='ignore'):
            agree = known & (np.abs(ranges - self.room_reference) <= tolerance)
        disagree = np.count_nonzero(known & ~agree) / max(1, np.count_nonzero(known))
        if disagree < SCENE_CHANGE_FRACTION:
            self.scene_change_since = None
            return False
        if self.scene_change_since is None:
            self.scene_change_since = now
        return now - self.scene_change_since >= SCENE_CHANGE_SECONDS

    def _tolerance(self):
        reference = np.where(np.isfinite(self.reference), self.reference, 0.)
        return BASE_TOLERANCE + RELATIVE_TOLERANCE * reference + NOISE_FACTOR * self.noise

    def _classify(self, ranges, valid, blocked, now):
        known = np.isfinite(self.reference)
        tolerance = self._tolerance()
        with np.errstate(invalid='ignore'):
            delta = ranges - self.reference
        matches = valid & known & (np.abs(delta) <= tolerance)
        nearer = valid & ((known & (delta < -tolerance)) | ~known)
        edge_match = np.zeros_like(matches)
        if self.room is not None and self.room.edge_rays is not None:
            # At a depth edge the beam flips between both surfaces: a reading
            # that matches a neighbouring ray's background is not foreground.
            padded = np.pad(self.reference, 1, constant_values=np.inf)
            neighbour = np.stack((padded[:-2], padded[1:-1], padded[2:]))
            with np.errstate(invalid='ignore'):
                near_neighbour = np.any(np.abs(ranges - neighbour) <= tolerance, axis=0)
            edge_match = self.room.edge_rays & valid & near_neighbour & ~matches
            nearer &= ~edge_match
        farther = known & ~matches & ~edge_match & ~nearer & ((~valid & ~blocked) | (valid & (delta > tolerance)))

        # Follow slow drift and learn the noise of matching rays.
        self.reference[matches] += BACKGROUND_RATE * delta[matches]
        self.noise[matches] += BACKGROUND_RATE * (np.abs(delta[matches]) - self.noise[matches])

        # A surface that disappears for several scans was moved away.
        self.farther_count = np.where(farther, self.farther_count + 1, 0)
        promote = (farther & valid & (self.farther_count >= FARTHER_PROMOTE_SCANS)) | \
                  (farther & ~valid & (self.farther_count >= NO_RETURN_PROMOTE_SCANS))
        self.reference[promote] = ranges[promote]
        self.noise[promote] = 0.
        self.farther_count[promote] = 0

        self.near_since = np.where(nearer, np.where(np.isnan(self.near_since), now, self.near_since), np.nan)
        # Edge matches count as static, but never move the background itself.
        return nearer, matches | edge_match

    def _absorb(self, ranges, foreground, now):
        protected = np.zeros(len(ranges), dtype=bool)
        for track in self.tracks:
            if track.confirmed:
                protected[track.rays] = True
        absorb = foreground & ~protected & (now - self.near_since >= ABSORB_SECONDS)
        self.reference[absorb] = ranges[absorb]
        self.noise[absorb] = 0.
        self.near_since[absorb] = np.nan

    # ------------------------------------------------------- clustering
    def _person_candidates(self, foreground, points, distances):
        rays = np.flatnonzero(foreground)
        if not len(rays):
            return []
        step = abs(self.angles[1] - self.angles[0]) if len(self.angles) > 1 else 0.
        groups, current = [], [rays[0]]
        for previous, ray in zip(rays, rays[1:]):
            limit = max(JOIN_DISTANCE, JOIN_ANGULAR_FACTOR * distances[ray] * step * (ray - previous))
            if ray - previous > MAX_RAY_GAP + 1 or np.linalg.norm(points[ray] - points[previous]) > limit:
                groups.append(current)
                current = []
            current.append(ray)
        groups.append(current)

        clusters = []
        for group in groups:
            group = np.asarray(group)
            close = np.median(distances[group]) < CLOSE_RANGE
            if len(group) < (MIN_CLOSE_CLUSTER_POINTS if close else MIN_CLUSTER_POINTS):
                continue
            width = float(np.linalg.norm(points[group[-1]] - points[group[0]]))
            centroid = points[group].mean(axis=0)
            if width > MAX_PERSON_WIDTH or np.linalg.norm(centroid) < MIN_PERSON_RANGE:
                continue
            clusters.append(_Cluster(group, centroid, width))

        # Two legs seen separately belong to one person.
        merged, used = [], set()
        for i, a in enumerate(clusters):
            if i in used:
                continue
            best = None
            for j in range(i + 1, len(clusters)):
                if j in used:
                    continue
                b = clusters[j]
                if np.linalg.norm(a.centroid - b.centroid) > LEG_PAIR_DISTANCE:
                    continue
                rays_ab = np.concatenate((a.rays, b.rays))
                width = float(np.linalg.norm(points[rays_ab.max()] - points[rays_ab.min()]))
                if width <= MAX_PERSON_WIDTH and (best is None or width < best[1]):
                    best = (j, width, rays_ab)
            if best is None:
                merged.append(a)
            else:
                j, width, rays_ab = best
                used.add(j)
                merged.append(_Cluster(np.sort(rays_ab), points[rays_ab].mean(axis=0), width))
        return merged

    # --------------------------------------------------------- tracking
    def _track(self, candidates, now, dt):
        predicted = [t.pos + t.vel * dt for t in self.tracks]
        pairs = sorted(
            (float(np.linalg.norm(p - c.centroid)), ti, ci)
            for ti, p in enumerate(predicted) for ci, c in enumerate(candidates)
        )
        matched_tracks, matched_candidates = set(), set()
        for distance, ti, ci in pairs:
            if distance > GATE_DISTANCE or ti in matched_tracks or ci in matched_candidates:
                continue
            matched_tracks.add(ti); matched_candidates.add(ci)
            track, cluster = self.tracks[ti], candidates[ci]
            residual = cluster.centroid - predicted[ti]
            track.pos = predicted[ti] + ALPHA * residual
            if dt > 0:
                track.vel = track.vel + BETA * residual / dt
                speed = np.linalg.norm(track.vel)
                if speed > MAX_SPEED:
                    track.vel *= MAX_SPEED / speed
            track.hits += 1
            track.last_seen = now
            track.rays = cluster.rays
            track.width = cluster.width
            if np.linalg.norm(track.pos - track.anchor) >= STILL_TRAVEL:
                track.anchor = track.pos.copy()
                track.last_moved = now
            if track.hits >= CONFIRM_HITS and np.linalg.norm(track.pos - track.origin) >= CONFIRM_TRAVEL:
                track.confirmed = True
                track.origin = track.pos.copy()   # must travel again after a long still phase

        for ci, cluster in enumerate(candidates):
            if ci not in matched_candidates:
                self.tracks.append(_Track(next(self.ids), cluster.centroid.copy(), np.zeros(2),
                                          cluster.centroid.copy(), cluster.centroid.copy(), now, now,
                                          width=cluster.width, rays=cluster.rays))

        kept = []
        for ti, track in enumerate(self.tracks):
            if ti < len(predicted) and ti not in matched_tracks:
                track.pos = predicted[ti]
            if now - track.last_seen > LOST_SECONDS:
                continue
            if track.confirmed and now - track.last_moved > STILL_PERSON_SECONDS:
                track.confirmed = False   # long-still "person" is more likely an object
            kept.append(track)
        self.tracks = kept


# Name used by the GUI; keeps the detector swappable.
Detector = PersonTracker
