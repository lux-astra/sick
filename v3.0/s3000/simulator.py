"""Synthetic S3000 scans. Output is clearly simulated, never a device recording.

A Scene is a rectangular room with round posts and walking people. People are
modelled as two legs (about 12 cm across) that swing while walking, which is
what a scanner mounted near the floor actually sees. The scene also reports
ground truth (person positions and which people are visible) for tests and the
detection benchmark in tools/evaluate.py.
"""
from dataclasses import dataclass, field
import math
import struct

import numpy as np

from .protocol import Scan, crc16


SCAN_PERIOD = .03          # s, measured from a real S3000 recording (about 33 scans/s)
LEG_RADIUS = .06           # m
TORSO_RADIUS = .16         # m, scanner mounted at hip/torso height
ARM_RADIUS = .045          # m
NOISE = .01                # m, range noise (1 sigma)
NO_RETURN = .05            # m, what the real scanner reports when nothing reflects


@dataclass
class Walker:
    """A person following a closed path of waypoints at a constant speed."""
    path: list[tuple[float, float]]
    speed: float = 1.0                     # m/s
    start: float = 0.                      # s until the person enters the scene
    pauses: dict[int, float] = field(default_factory=dict)   # waypoint index -> seconds standing
    leave: float | None = None             # s when the person leaves the scene
    stance: float = .2                     # m between the legs (side by side)
    shape: str = 'legs'                    # 'legs' (scanner near the floor) or 'body' (torso + arms)

    def __post_init__(self):
        points = np.asarray(self.path + self.path[:1], dtype=float)
        self._legs = []                    # (start, end, duration) for walking and pausing
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            length = float(np.linalg.norm(b - a))
            if length > 0:
                self._legs.append((a, b, length / self.speed))
            pause = self.pauses.get((i + 1) % len(self.path), 0.)
            if pause > 0:
                self._legs.append((b, b, pause))
        self._cycle = sum(duration for _, _, duration in self._legs)

    def present(self, t):
        return t >= self.start and (self.leave is None or t < self.leave)

    def state(self, t):
        """Centre (x, y), heading unit vector, and whether the person is walking."""
        local = (t - self.start) % self._cycle
        for a, b, duration in self._legs:
            if local <= duration:
                if np.allclose(a, b):
                    # Standing: keep the previous heading.
                    return a.copy(), self._heading_before(a), False
                f = local / duration
                heading = (b - a) / np.linalg.norm(b - a)
                return a + f * (b - a), heading, True
            local -= duration
        a, b, _ = self._legs[-1]
        return b.copy(), self._heading_before(b), False

    def _heading_before(self, point):
        for a, b, _ in self._legs:
            if np.allclose(b, point) and not np.allclose(a, b):
                return (b - a) / np.linalg.norm(b - a)
        return np.array([1., 0.])

    def legs(self, t):
        """Circles the scanner plane cuts through: (centre, radius)."""
        centre, heading, walking = self.state(t)
        side = np.array([-heading[1], heading[0]])
        if self.shape == 'body':
            swing = .15 * math.sin(2 * math.pi * 1.0 * (t - self.start)) if walking else 0.
            return [(centre, TORSO_RADIUS),
                    (centre + side * .24 + heading * swing, ARM_RADIUS),
                    (centre - side * .24 - heading * swing, ARM_RADIUS)]
        # About one stride per second; the legs swing in opposite directions.
        swing = .22 * math.sin(2 * math.pi * 1.0 * (t - self.start)) if walking else 0.
        left = centre + side * self.stance / 2 + heading * swing
        right = centre - side * self.stance / 2 - heading * swing
        return [(left, LEG_RADIUS), (right, LEG_RADIUS)]


@dataclass
class Scene:
    half_width: float = 5.
    depth: float = 7.
    behind: float = 1.
    # x, y, radius[, appears at t, disappears at t]: posts, chair legs, a box set down later
    posts: list[tuple] = field(default_factory=list)
    walkers: list[Walker] = field(default_factory=list)
    count: int = 381
    noise: float = NOISE
    seed: int = 1
    # Real-data effects (all off by default, see tools/evaluate.py for realistic values):
    dropout: float = 0.          # chance a ray gets no return at all (reported as NO_RETURN)
    person_dropout: float = 0.   # extra chance on people (dark clothing)
    edge_flicker: float = 0.     # chance a ray at a depth edge returns its neighbour's surface
    outliers: float = 0.         # chance of a heavy-tailed range error (up to +-10 cm)

    def __post_init__(self):
        self.angles = np.radians(-5 + np.arange(self.count) * 190 / (self.count - 1))
        self.directions = np.column_stack((np.cos(self.angles), np.sin(self.angles)))
        self.rng = np.random.default_rng(self.seed)

    def _room(self):
        dx, dy = self.directions[:, 0], self.directions[:, 1]
        with np.errstate(divide='ignore'):
            side = np.where(np.abs(dx) > 1e-9, self.half_width / np.abs(dx), np.inf)
            front = np.where(dy > 1e-9, self.depth / dy, np.inf)
            back = np.where(dy < -1e-9, self.behind / -dy, np.inf)
        return np.minimum(side, np.minimum(front, back))

    def _circle(self, centre, radius):
        projection = self.directions @ centre
        disc = projection ** 2 - (centre @ centre - radius ** 2)
        hit = (projection > 0) & (disc >= 0)
        return np.where(hit, projection - np.sqrt(np.maximum(disc, 0)), np.inf)

    def ranges(self, t, *, with_owner=False):
        """Measured range per ray at time t; optionally which object each ray hit.

        owner: -1 room or post, k >= 0 walker k.
        """
        ranges = self._room()
        owner = np.full(self.count, -1)
        for x, y, radius, *window in self.posts:
            if window and not (window[0] <= t < (window[1] if len(window) > 1 else np.inf)):
                continue
            ranges = np.minimum(ranges, self._circle(np.array([x, y]), radius))
        for k, walker in enumerate(self.walkers):
            if not walker.present(t):
                continue
            for centre, radius in walker.legs(t):
                hit = self._circle(centre, radius)
                closer = hit < ranges
                ranges = np.where(closer, hit, ranges)
                owner[closer] = k
        if self.edge_flicker:
            # The beam footprint straddles a depth edge: sometimes the other surface answers.
            jump_left = np.abs(np.diff(ranges, prepend=ranges[0])) > .3
            jump_right = np.abs(np.diff(ranges, append=ranges[-1])) > .3
            flick = self.rng.random(self.count) < self.edge_flicker
            left = np.r_[ranges[0], ranges[:-1]]
            right = np.r_[ranges[1:], ranges[-1]]
            take_left = flick & jump_left & (left > ranges)
            take_right = flick & jump_right & (right > ranges) & ~take_left
            ranges = np.where(take_left, left, np.where(take_right, right, ranges))
            owner = np.where(take_left | take_right, -1, owner)
        ranges = ranges + self.rng.normal(0, self.noise, self.count)
        if self.outliers:
            wild = self.rng.random(self.count) < self.outliers
            ranges = ranges + wild * self.rng.uniform(-.1, .1, self.count)
        if self.dropout or self.person_dropout:
            chance = self.dropout + self.person_dropout * (owner >= 0)
            lost = self.rng.random(self.count) < chance
            ranges = np.where(lost, NO_RETURN, ranges)
            owner = np.where(lost, -1, owner)
        ranges = np.clip(ranges, .01, 81.91)
        return (ranges, owner) if with_owner else ranges

    def truth(self, t, owner=None, min_rays=2):
        """Ground truth: list of (walker index, centre, visible)."""
        result = []
        for k, walker in enumerate(self.walkers):
            if not walker.present(t):
                continue
            centre, _, _ = walker.state(t)
            visible = owner is not None and np.count_nonzero(owner == k) >= min_rays
            result.append((k, centre, visible))
        return result

    def frame(self, number):
        t = number * SCAN_PERIOD
        return encode(self.ranges(t), number)

    def scan(self, number):
        """Generate the same quantized measurements without a binary round trip."""
        words = np.clip(np.rint(self.ranges(number * SCAN_PERIOD) * 100), 1, 8191)
        return Scan(number & 0xffffffff, 0, 0x103, 0, 7, tuple(words.astype(np.uint16).tolist()))


def encode(ranges, number=0, version=0x103, status=0):
    words = [min(8191, max(1, round(r * 100))) for r in ranges]
    size = 26 + len(words) * 2
    frame = bytes(6) + struct.pack('>H', (size - 4) // 2) + b'\xff\x07'
    frame += struct.pack('<HHIH', version, status, number & 0xffffffff, 0)
    frame += b'\xbb\xbb\x11\x11' + struct.pack(f'<{len(words)}H', *words)
    return frame + struct.pack('<H', crc16(frame[4:]))


def demo_scene():
    """The scene shown in simulation mode."""
    return Scene(
        posts=[(-2.8, 2.4, .11), (2.7, 2.0, .10), (.2, 5.2, .11)],
        walkers=[
            # Crosses the room, stops in the middle for a few seconds.
            Walker([(-4.2, 3.6), (0., 3.4), (4.2, 3.6), (0., 3.4)], speed=.9, start=2.,
                   pauses={1: 4.}),
            # Walks a loop at the back, passing behind the first person and a post.
            Walker([(-3.5, 5.8), (3.5, 5.8), (3.0, 4.6), (-3.0, 4.6)], speed=1.2, start=5.),
        ],
    )


def make_frame(number=0, count=761, version=0x103, *, include_object=True):
    """Compatibility helper for protocol tests: one frame of a simple scene."""
    scene = Scene(count=count, noise=0, walkers=[] if not include_object else
                  [Walker([(-1., 3.), (1., 3.)], speed=1.)])
    return encode(scene.ranges(number * SCAN_PERIOD), number, version)
