"""People detection and tracking for a fixed S3000.

Per scan (see Detector.update):

1. Blinded scans (lockout, covered window) are skipped; tracks just coast.
2. The per-ray background (background.py) marks foreground: returns clearly
   nearer than the learned room.
3. Foreground returns are grouped into clusters. Returns on learned walls and
   static objects are dropped (edge noise, not people).
4. Clusters become person hypotheses: two leg-sized clusters close together
   (a pair of legs, strongest evidence), one body-sized cluster, or a single
   leg (weakest; the other leg may be hidden).
5. A constant-velocity Kalman filter per track, with gated nearest-neighbour
   association. Each track collects evidence (log-odds style): leg/body shape
   adds, a miss where the person should have been visible subtracts, a miss
   behind something nearer (occlusion) costs nothing, so people keep their ID
   when someone walks in front of them.
6. A track is shown as a person once it has enough evidence and has actually
   moved. Static clutter never moves, so it never turns into a person; a
   person who stops stays tracked.
7. The room model (room.py) is rebuilt from the background when it changed.
"""
from collections import deque
from dataclasses import dataclass, field
import itertools

import numpy as np

from . import room as room_model
from .background import Background, MAX_DISTANCE, MIN_DISTANCE, MIN_VALID_FRACTION, valid_mask


# Clustering
CLUSTER_JOIN = .13               # m between neighbouring returns ...
CLUSTER_ANGULAR = 2.5            # ... or this many ray spacings at long range
MAX_RAY_GAP = 2                  # missing rays allowed inside a cluster
CLOSE_RANGE = 3.                 # m, nearer clusters need more returns
MIN_POINTS_CLOSE, MIN_POINTS_FAR = 3, 2
MIN_PERSON_RANGE = .35           # m, nearer is a hand or dirt on the window
STATIC_EDGE_DISTANCE = .07       # m, returns this close to walls/objects are not people
LEG_WIDTH = (.03, .25)           # m
BODY_WIDTH = (.25, .8)           # m
LEG_PAIR = (.08, .65)            # m between the two leg centres
LEG_RANGE_DIFFERENCE = .45       # m
LEG_OFFSET, BODY_OFFSET = .05, .1   # m from the visible surface back to the centre

# Evidence per observation (log-odds style)
EVIDENCE = {'pair': .8, 'body': .45, 'leg': .2}
MISS_PENALTY = .35               # per scan the person should have been visible but was not
CONFIRM_EVIDENCE = 3.
CONFIRM_TRAVEL = .4              # m from where the track appeared
CONFIRM_AGE = .25                # s
MAX_EVIDENCE = 12.

# Kalman filter
ACCELERATION_NOISE = 3.          # m/s^2, people stop and turn quickly
MEASUREMENT_NOISE = {'pair': .05, 'body': .07, 'leg': .1}
GATE = 13.8                      # chi-square, 2 dof, 99.9 %
MAX_GATE_DISTANCE = 1.           # m
NEAR_GATE = .4                   # m, always close enough (sharp turns beat the filter)
MAX_SPEED = 3.                   # m/s

# Track life
TENTATIVE_TIMEOUT = .25          # s without observation
VISIBLE_MISS_TIMEOUT = .6        # s missed while the position was in plain view
OCCLUDED_TIMEOUT = 2.5           # s of coasting behind something
COASTING_AFTER = .15             # s, then the marker is drawn as "predicted"
COAST_DAMPING = .5               # s, velocity decay while unobserved (people stop and turn)
SHOW_COASTING = 1.               # s a predicted marker stays on screen
REACQUIRE_DISTANCE = 1.2         # m from the last real observation of a lost person
DUPLICATE_DISTANCE = .35         # m
STILL_RELEASE = 120.             # s without moving: release a static "person"
TRAIL_SECONDS = 6.
PROTECT_RADIUS = .45             # m around people the background may not absorb
ROOM_REBUILD_SECONDS = 1.


@dataclass
class Person:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    coasting: bool = False
    trail: list[tuple[float, float]] = field(default_factory=list)

    @property
    def speed(self):
        return float(np.hypot(self.vx, self.vy))


@dataclass
class Result:
    """Everything the GUI needs for one processed scan."""
    time: float
    people: list[Person]
    ready: bool                  # background learned
    blinded: bool = False
    status: int = 0
    foreground: np.ndarray | None = None
    room: room_model.RoomModel | None = None


@dataclass
class Hypothesis:
    position: np.ndarray
    kind: str                    # 'pair', 'body' or 'leg'
    rays: np.ndarray


class _Track:
    ids = itertools.count(1)

    def __init__(self, hypothesis, now):
        self.id = next(_Track.ids)
        self.x = np.r_[hypothesis.position, 0., 0.]
        self.P = np.diag([.05 ** 2, .05 ** 2, 1., 1.])
        self.origin = hypothesis.position.copy()
        self.observed = hypothesis.position.copy()
        self.anchor = hypothesis.position.copy()
        self.first_seen = self.last_seen = self.last_moved = now
        self.visible_miss_since = None
        self.evidence = EVIDENCE[hypothesis.kind]
        self.hits = 1
        self.moved = False
        self.confirmed = False
        self.rays = hypothesis.rays
        self.trail = deque([(now, *hypothesis.position)])

    @property
    def position(self):
        return self.x[:2]

    def predict(self, dt, now):
        if dt <= 0:
            return
        if now - self.last_seen > COASTING_AFTER:
            self.x[2:] *= np.exp(-dt / COAST_DAMPING)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * ACCELERATION_NOISE ** 2

    def distance(self, hypothesis):
        """Mahalanobis distance squared to a hypothesis."""
        S = self.P[:2, :2] + np.eye(2) * MEASUREMENT_NOISE[hypothesis.kind] ** 2
        residual = hypothesis.position - self.position
        return float(residual @ np.linalg.solve(S, residual))

    def correct(self, hypothesis, now):
        R = np.eye(2) * MEASUREMENT_NOISE[hypothesis.kind] ** 2
        H = np.eye(2, 4)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (hypothesis.position - self.position)
        self.P = (np.eye(4) - K @ H) @ self.P
        speed = np.linalg.norm(self.x[2:])
        if speed > MAX_SPEED:
            self.x[2:] *= MAX_SPEED / speed
        self.evidence = min(MAX_EVIDENCE, self.evidence + EVIDENCE[hypothesis.kind])
        self.hits += 1
        self.last_seen = now
        self.observed = hypothesis.position.copy()
        self.visible_miss_since = None
        self.rays = hypothesis.rays
        if np.linalg.norm(self.position - self.origin) >= CONFIRM_TRAVEL:
            self.moved = True
        if np.linalg.norm(self.position - self.anchor) >= CONFIRM_TRAVEL:
            self.anchor = self.position.copy()
            self.last_moved = now
        if not self.confirmed and self.moved and self.evidence >= CONFIRM_EVIDENCE \
                and now - self.first_seen >= CONFIRM_AGE:
            self.confirmed = True
        self.trail.append((now, *self.position))
        while self.trail and now - self.trail[0][0] > TRAIL_SECONDS:
            self.trail.popleft()

    def reacquire(self, hypothesis, now):
        """A lost person shows up again: restart the filter there, keep the ID."""
        self.x = np.r_[hypothesis.position, 0., 0.]
        self.P = np.diag([.05 ** 2, .05 ** 2, 1., 1.])
        self.correct(hypothesis, now)

    def miss(self, now, visible):
        if not visible:
            self.visible_miss_since = None
            return
        if self.visible_miss_since is None:
            self.visible_miss_since = now
        self.evidence -= MISS_PENALTY

    def expired(self, now):
        if not self.confirmed:
            return now - self.last_seen > TENTATIVE_TIMEOUT or self.evidence < -1
        if self.visible_miss_since is not None and now - self.visible_miss_since > VISIBLE_MISS_TIMEOUT:
            return True
        return now - self.last_seen > OCCLUDED_TIMEOUT

    def person(self, now):
        return Person(self.id, float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3]),
                      coasting=now - self.last_seen > COASTING_AFTER,
                      trail=[(x, y) for _, x, y in self.trail])


class Detector:
    def __init__(self):
        self.background = Background()
        self.tracks = []
        self.room = None
        self.static_edges = np.empty((0, 2, 2))
        self._room_version = -1
        self._room_at = -np.inf
        self.angles = None
        self.last_time = None

    def update(self, scan, now):
        distances = np.asarray(scan.distances, dtype=float)
        if self.angles is None or len(self.angles) != len(distances):
            self.__init__()
            self.angles = np.asarray(scan.angles, dtype=float)
        dt = 0. if self.last_time is None else max(0., now - self.last_time)
        self.last_time = now
        for track in self.tracks:
            track.predict(dt, now)

        valid = valid_mask(distances)
        if np.mean(valid) < MIN_VALID_FRACTION:
            self._expire(now)
            return Result(now, self._people(now), self.background.ready, blinded=True,
                          status=scan.status, room=self.room)

        points = room_model.ray_points(np.where(valid, distances, np.nan), self.angles)
        classified = self.background.update(distances, now, self._protected(points, valid))
        self._maybe_rebuild_room(now)
        if classified is None:
            return Result(now, [], False, status=scan.status, room=self.room)
        foreground, _ = classified

        hypotheses = self._hypotheses(foreground, points, distances)
        self._associate(hypotheses, now, distances, valid)
        self._expire(now)
        return Result(now, self._people(now), True, status=scan.status,
                      foreground=foreground, room=self.room)

    # ------------------------------------------------------------ room
    def _maybe_rebuild_room(self, now):
        bg = self.background
        if not bg.ready or bg.version == self._room_version or now - self._room_at < ROOM_REBUILD_SECONDS:
            return
        self.room = room_model.build(bg.reference, self.angles, bg.blocked_fraction, previous=self.room)
        self.static_edges = np.concatenate((
            room_model.segment_array(self.room.segments), room_model.object_edges(self.room.objects)))
        self._room_version = bg.version
        self._room_at = now

    def _protected(self, points, valid):
        protected = np.zeros(len(points), dtype=bool)
        for track in self.tracks:
            if track.confirmed:
                protected |= valid & (np.linalg.norm(points - track.position, axis=1) < PROTECT_RADIUS)
        return protected

    # ----------------------------------------------------- hypotheses
    def _clusters(self, foreground, points, distances):
        rays = np.flatnonzero(foreground)
        if not len(rays):
            return []
        step = abs(self.angles[1] - self.angles[0])
        groups, current = [], [rays[0]]
        for previous, ray in zip(rays, rays[1:]):
            gap = ray - previous
            limit = max(CLUSTER_JOIN, CLUSTER_ANGULAR * distances[ray] * step * gap)
            if gap > MAX_RAY_GAP + 1 or np.linalg.norm(points[ray] - points[previous]) > limit:
                groups.append(current)
                current = []
            current.append(ray)
        groups.append(current)

        clusters = []
        for group in map(np.asarray, groups):
            pts = points[group]
            centre = pts.mean(axis=0)
            distance = np.linalg.norm(centre)
            if len(group) < (MIN_POINTS_CLOSE if distance < CLOSE_RANGE else MIN_POINTS_FAR):
                continue
            if distance < MIN_PERSON_RANGE:
                continue
            if np.mean(room_model.near_edges(pts, self.static_edges, STATIC_EDGE_DISTANCE)) > .5:
                continue
            width = float(np.linalg.norm(pts[-1] - pts[0]))
            clusters.append((group, centre, width))
        return clusters

    def _hypotheses(self, foreground, points, distances):
        legs, result = [], []
        for rays, centre, width in self._clusters(foreground, points, distances):
            if LEG_WIDTH[0] <= width <= LEG_WIDTH[1]:
                legs.append((rays, centre))
            elif BODY_WIDTH[0] < width <= BODY_WIDTH[1]:
                result.append(Hypothesis(_behind(centre, BODY_OFFSET), 'body', rays))

        # Pair legs greedily, closest pairs first.
        pairs = sorted(
            (np.linalg.norm(a[1] - b[1]), i, j)
            for i, a in enumerate(legs) for j, b in enumerate(legs) if i < j
        )
        used = set()
        for spacing, i, j in pairs:
            if i in used or j in used or not LEG_PAIR[0] <= spacing <= LEG_PAIR[1]:
                continue
            a, b = legs[i], legs[j]
            if abs(np.linalg.norm(a[1]) - np.linalg.norm(b[1])) > LEG_RANGE_DIFFERENCE:
                continue
            used.update((i, j))
            centre = _behind((a[1] + b[1]) / 2, LEG_OFFSET)
            result.append(Hypothesis(centre, 'pair', np.concatenate((a[0], b[0]))))
        for i, (rays, centre) in enumerate(legs):
            if i not in used:
                result.append(Hypothesis(_behind(centre, LEG_OFFSET), 'leg', rays))
        return result

    # -------------------------------------------------------- tracking
    def _associate(self, hypotheses, now, distances, valid):
        candidates = sorted(
            (track.distance(h), ti, hi)
            for ti, track in enumerate(self.tracks) for hi, h in enumerate(hypotheses)
            if np.linalg.norm(h.position - track.position) <= MAX_GATE_DISTANCE
        )
        matched_tracks, matched_hypotheses = set(), set()
        # Confirmed tracks choose first: an established person keeps its ID.
        for confirmed_pass in (True, False):
            for d2, ti, hi in candidates:
                track = self.tracks[ti]
                close = np.linalg.norm(hypotheses[hi].position - track.position) <= NEAR_GATE
                if track.confirmed != confirmed_pass or (d2 > GATE and not close):
                    continue
                if ti in matched_tracks or hi in matched_hypotheses:
                    continue
                matched_tracks.add(ti)
                matched_hypotheses.add(hi)
                track.correct(hypotheses[hi], now)

        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track.miss(now, self._in_view(track.position, distances, valid))

        for hi, h in enumerate(hypotheses):
            if hi in matched_hypotheses:
                continue
            # A lone leg next to a tracked person is that person's other leg.
            if h.kind == 'leg' and any(np.linalg.norm(t.position - h.position) < LEG_PAIR[1]
                                       for t in self.tracks):
                continue
            lost = [
                (np.linalg.norm(t.observed - h.position), ti) for ti, t in enumerate(self.tracks)
                if t.confirmed and ti not in matched_tracks and t.last_seen < now
                and np.linalg.norm(t.observed - h.position) <= REACQUIRE_DISTANCE
            ]
            if lost:
                _, ti = min(lost)
                matched_tracks.add(ti)
                self.tracks[ti].reacquire(h, now)
                continue
            self.tracks.append(_Track(h, now))

    def _in_view(self, position, distances, valid):
        """Would the scanner see something at this position (nothing nearer in front)?"""
        angle = np.arctan2(position[1], position[0])
        if not self.angles[0] <= angle <= self.angles[-1]:
            return False
        index = int(np.clip(np.searchsorted(self.angles, angle), 0, len(self.angles) - 1))
        window = slice(max(0, index - 3), index + 4)
        measured = np.where(valid[window], distances[window], np.inf)
        return bool(np.min(measured) > np.linalg.norm(position) - .25)

    def _expire(self, now):
        kept = [t for t in self.tracks if not t.expired(now)]
        # Two tracks on one person: keep the more established one.
        kept.sort(key=lambda t: (not t.confirmed, -t.hits))
        unique = []
        for track in kept:
            if any(np.linalg.norm(track.position - other.position) < DUPLICATE_DISTANCE for other in unique):
                continue
            if track.confirmed and now - track.last_moved > STILL_RELEASE:
                track.confirmed = False
                track.moved = False
                track.origin = track.position.copy()
            unique.append(track)
        self.tracks = unique

    def _people(self, now):
        return [t.person(now) for t in self.tracks if t.confirmed and now - t.last_seen <= SHOW_COASTING]


def _behind(surface_point, offset):
    distance = np.linalg.norm(surface_point)
    return surface_point * (distance + offset) / max(distance, 1e-9)
