"""People detection and tracking for a fixed S3000.

Per scan (see Detector.update):

1. Blinded scans (lockout, covered window) are skipped; tracks just coast.
2. The per-ray background (background.py) marks foreground: returns clearly
   nearer than the learned room.
3. Foreground returns are grouped into clusters (leg, body, wide, or a
   speck of one or two returns). Returns on learned walls and static objects
   are dropped (edge noise, not people).
4. Track-guided association: every existing track (a constant-velocity Kalman
   filter) looks for its best explanation near its predicted position: a pair
   of legs, a body, a single leg, a slice of a wide blob (people walking
   shoulder to shoulder) or, far away, a speck. Each return can belong to only
   one person, established people choose first. This keeps people apart that
   walk close together and keeps far people with only a few returns.
5. Leftover clusters start new tracks: two legs close together, a body, or a
   single leg. Near a person who was just lost, a new track takes over that
   person's ID right away.
6. Each track collects evidence (log-odds style): leg/body shape adds, a miss
   where the person should have been visible subtracts, a miss behind
   something nearer (occlusion) costs nothing, so people keep their ID when
   someone walks in front of them.
7. A track is shown as a person once it has enough evidence and has actually
   moved. Static clutter never moves, so it never turns into a person; a
   person who stops stays tracked.
8. The room model (room.py) is rebuilt from the background when it changed.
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
TYPICAL_LEG_SPACING = .35        # m, wider pairs cost extra (could be two people's legs)
STANCE_WIDTH = .32               # m, legs side by side across the walking direction at most
STANCE_SPEED = .3                # m/s, above this the walking direction is known
LEG_OFFSET, BODY_OFFSET = .05, .1   # m from the visible surface back to the centre

PART_RADIUS = .35               # m around a prediction: a person's slice of a wide blob
# Cost added to the distance when choosing what explains a track (m)
KIND_COST = {'pair': 0., 'body': 0., 'part': .05, 'leg': .1, 'speck': .15}

# Evidence per observation (log-odds style)
EVIDENCE = {'pair': .8, 'body': .45, 'part': .3, 'leg': .2, 'speck': .05}
MISS_PENALTY = .35               # per scan the person should have been visible but was not
CONFIRM_EVIDENCE = 3.
CONFIRM_TRAVEL = .4              # m from where the track appeared
CONFIRM_AGE = .25                # s
MAX_EVIDENCE = 12.

# Kalman filter
ACCELERATION_NOISE = 3.          # m/s^2, people stop and turn quickly
MEASUREMENT_NOISE = {'pair': .05, 'body': .07, 'part': .1, 'leg': .12, 'speck': .15}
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
LOST_MEMORY = 3.                 # s a dropped person can still come back with the same ID
LOST_SPEED = .8                  # m/s the search radius around a lost person grows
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
class Cluster:
    rays: np.ndarray
    points: np.ndarray
    centre: np.ndarray
    width: float
    kind: str                    # 'leg', 'body', 'wide' or 'speck'


@dataclass
class Hypothesis:
    position: np.ndarray
    kind: str                    # 'pair', 'body', 'part', 'leg' or 'speck'
    rays: np.ndarray
    cost: float = 0.             # extra association cost (m) for unlikely shapes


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
        self.lost = []               # (track, lost at): recently dropped people
        self.room = None
        self.static_edges = np.empty((0, 2, 2))
        self._room_version = -1
        self._room_at = -np.inf
        self.angles = None
        self.directions = None
        self.last_time = None

    def update(self, scan, now):
        distances = np.asarray(scan.distances, dtype=float)
        if self.angles is None or len(self.angles) != len(distances):
            self.__init__()
            self.angles = np.asarray(scan.angles, dtype=float)
            self.directions = np.column_stack((np.cos(self.angles), np.sin(self.angles)))
        dt = 0. if self.last_time is None else max(0., now - self.last_time)
        self.last_time = now
        for track in self.tracks:
            track.predict(dt, now)

        valid = valid_mask(distances)
        if np.mean(valid) < MIN_VALID_FRACTION:
            self._expire(now)
            return Result(now, self._people(now), self.background.ready, blinded=True,
                          status=scan.status, room=self.room)

        points = self.directions * np.where(valid, distances, 0)[:, None]
        classified = self.background.update(distances, now, self._protected(points, valid))
        self._maybe_rebuild_room(now)
        if classified is None:
            return Result(now, [], False, status=scan.status, room=self.room)
        foreground, _ = classified

        clusters = self._clusters(foreground, points, distances)
        self._associate(clusters, now, distances, valid)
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

    # ------------------------------------------------------- clusters
    def _clusters(self, foreground, points, distances):
        rays = np.flatnonzero(foreground)
        if not len(rays):
            return []
        step = abs(self.angles[1] - self.angles[0])
        gaps = np.diff(rays)
        limits = np.maximum(CLUSTER_JOIN, CLUSTER_ANGULAR * distances[rays[1:]] * step * gaps)
        delta = np.diff(points[rays], axis=0)
        separation = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
        splits = np.flatnonzero((gaps > MAX_RAY_GAP + 1) | (separation > limits)) + 1
        groups = np.split(rays, splits) if len(splits) else (rays,)

        clusters = []
        for group in groups:
            pts = points[group]
            centre = pts.mean(axis=0)
            distance = np.linalg.norm(centre)
            if distance < MIN_PERSON_RANGE:
                continue
            if np.mean(room_model.near_edges(pts, self.static_edges, STATIC_EDGE_DISTANCE)) > .5:
                continue
            width = float(np.linalg.norm(pts[-1] - pts[0]))
            if len(group) < (MIN_POINTS_CLOSE if distance < CLOSE_RANGE else MIN_POINTS_FAR) \
                    or width < LEG_WIDTH[0]:
                kind = 'speck'
            elif width <= LEG_WIDTH[1]:
                kind = 'leg'
            elif width <= BODY_WIDTH[1]:
                kind = 'body'
            else:
                kind = 'wide'
            clusters.append(Cluster(group, pts, centre, width, kind))
        return clusters

    # ---------------------------------------------------- association
    def _candidates(self, track, clusters):
        """Everything near the track's prediction that could be this person."""
        prediction = track.position
        near = [c for c in clusters
                if np.min(np.linalg.norm(c.points - prediction, axis=1)) <= MAX_GATE_DISTANCE]
        result = []
        small = [c for c in near if c.kind in ('leg', 'speck')]
        for c in near:
            if c.kind == 'wide':
                inside = np.linalg.norm(c.points - prediction, axis=1) <= PART_RADIUS
                if np.count_nonzero(inside) >= 2:
                    result.append(Hypothesis(_behind(c.points[inside].mean(axis=0), BODY_OFFSET),
                                             'part', c.rays[inside]))
            else:
                offset = BODY_OFFSET if c.kind == 'body' else LEG_OFFSET
                result.append(Hypothesis(_behind(c.centre, offset), c.kind, c.rays))
        speed = np.linalg.norm(track.x[2:])
        across = np.array([-track.x[3], track.x[2]]) / speed if speed > STANCE_SPEED else None
        for i, a in enumerate(small):
            for b in small[i + 1:]:
                if a.kind == b.kind == 'speck':
                    continue
                if across is not None and abs((b.centre - a.centre) @ across) > STANCE_WIDTH:
                    continue          # one leg of two people walking one behind the other
                if _leg_pair(a.centre, b.centre):
                    centre = (_behind(a.centre, LEG_OFFSET) + _behind(b.centre, LEG_OFFSET)) / 2
                    h = Hypothesis(centre, 'pair', np.concatenate((a.rays, b.rays)))
                    h.cost = max(0., np.linalg.norm(a.centre - b.centre) - TYPICAL_LEG_SPACING)
                    result.append(h)
        return result

    def _associate(self, clusters, now, distances, valid):
        used = np.zeros(len(distances), dtype=bool)
        options = []
        for ti, track in enumerate(self.tracks):
            for h in self._candidates(track, clusters):
                offset = float(np.linalg.norm(h.position - track.position))
                if offset > MAX_GATE_DISTANCE:
                    continue
                if offset > NEAR_GATE and track.distance(h) > GATE:
                    continue
                if h.kind == 'speck' and not track.confirmed:
                    continue          # specks only keep established people alive
                options.append((offset + KIND_COST[h.kind] + h.cost, ti, h))
        options.sort(key=lambda o: o[:2])

        matched, one_legged = set(), []
        # Confirmed tracks choose first: an established person keeps its ID.
        for confirmed_pass in (True, False):
            for _, ti, h in options:
                track = self.tracks[ti]
                if track.confirmed != confirmed_pass or ti in matched or np.any(used[h.rays]):
                    continue
                matched.add(ti)
                used[h.rays] = True
                track.correct(h, now)
                if h.kind != 'pair':
                    one_legged.append(track)      # a leg or arm nearby may still be theirs

        for ti, track in enumerate(self.tracks):
            if ti not in matched:
                track.miss(now, self._in_view(track.position, distances, valid))

        for h in self._births(clusters, used):
            # A lone leg next to a person seen with one leg, as a body (arms) or
            # not at all is part of that person.
            if h.kind == 'leg' and any(np.linalg.norm(t.position - h.position) < LEG_PAIR[1]
                                       for t in self.tracks
                                       if t in one_legged or self.tracks.index(t) not in matched):
                continue
            beside_someone = any(np.linalg.norm(self.tracks[ti].position - h.position) < 2 * DUPLICATE_DISTANCE
                                 for ti in matched)
            # Leftovers right next to someone already explained never take over a lost ID.
            revived = None if beside_someone else self._revive(h, now, matched)
            if revived is not None:
                matched.add(revived)
                continue
            self.tracks.append(_Track(h, now))

    def _births(self, clusters, used):
        """Hypotheses for new people from the returns no track explained."""
        legs, result = [], []
        for c in clusters:
            free = ~used[c.rays]
            if c.kind == 'speck' or not np.any(free):
                continue
            if c.kind == 'wide':
                if c.width <= 2 * BODY_WIDTH[1]:
                    result.extend(Hypothesis(_behind(part.mean(axis=0), BODY_OFFSET), 'body', rays)
                                  for rays, part in _slices(c.rays[free], c.points[free]))
            elif not np.all(free):
                continue              # partly explained by someone: not a new person
            elif c.kind == 'leg':
                legs.append(c)
            else:
                result.append(Hypothesis(_behind(c.centre, BODY_OFFSET), 'body', c.rays))

        # Pair legs greedily, closest pairs first.
        pairs = sorted((np.linalg.norm(a.centre - b.centre), i, j)
                       for i, a in enumerate(legs) for j, b in enumerate(legs) if i < j)
        paired = set()
        for _, i, j in pairs:
            if i in paired or j in paired or not _leg_pair(legs[i].centre, legs[j].centre):
                continue
            paired.update((i, j))
            centre = (_behind(legs[i].centre, LEG_OFFSET) + _behind(legs[j].centre, LEG_OFFSET)) / 2
            result.append(Hypothesis(centre, 'pair', np.concatenate((legs[i].rays, legs[j].rays))))
        result.extend(Hypothesis(_behind(c.centre, LEG_OFFSET), 'leg', c.rays)
                      for i, c in enumerate(legs) if i not in paired)
        return result

    def _revive(self, h, now, matched):
        """Give a new observation the ID of a person lost nearby a moment ago."""
        options = [
            (np.linalg.norm(t.observed - h.position), ti) for ti, t in enumerate(self.tracks)
            if t.confirmed and ti not in matched and t.last_seen < now
            and np.linalg.norm(t.observed - h.position) <= REACQUIRE_DISTANCE
        ]
        if options:
            _, ti = min(options)
            self.tracks[ti].reacquire(h, now)
            return ti
        lost = [
            (np.linalg.norm(t.observed - h.position), k) for k, (t, since) in enumerate(self.lost)
            if np.linalg.norm(t.observed - h.position)
            <= REACQUIRE_DISTANCE + LOST_SPEED * (now - since)
        ]
        if not lost:
            return None
        _, k = min(lost)
        track, _ = self.lost.pop(k)
        track.reacquire(h, now)
        self.tracks.append(track)
        return len(self.tracks) - 1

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
        kept = []
        for track in self.tracks:
            if not track.expired(now):
                kept.append(track)
            elif track.confirmed:
                self.lost.append((track, now))
        self.lost = [(t, since) for t, since in self.lost if now - since <= LOST_MEMORY]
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


def _leg_pair(a, b):
    """Could two leg clusters belong to one person?"""
    return LEG_PAIR[0] <= np.linalg.norm(a - b) <= LEG_PAIR[1] \
        and abs(np.linalg.norm(a) - np.linalg.norm(b)) <= LEG_RANGE_DIFFERENCE


def _slices(rays, points):
    """Cut a wide blob (people shoulder to shoulder) into person-wide slices."""
    start = 0
    for i in range(1, len(points) + 1):
        if i == len(points) or np.linalg.norm(points[i] - points[start]) > BODY_WIDTH[1] * .6:
            if i - start >= 2:
                yield rays[start:i], points[start:i]
            start = i


def _behind(surface_point, offset):
    distance = np.linalg.norm(surface_point)
    return surface_point * (distance + offset) / max(distance, 1e-9)
