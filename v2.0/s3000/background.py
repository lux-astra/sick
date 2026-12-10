"""Per-ray background model for a fixed scanner.

Every ray learns the range at which it normally hits something. A reading
clearly nearer than that is foreground (something new in front of the room).

* Warm-up: a high percentile of the first scans, so people walking through
  during warm-up do not end up in the background (they only shorten ranges).
* Matching rays follow slow drift and learn their own noise level.
* A ray that reads farther for a few scans had its surface removed: the
  background moves back.
* Foreground that stays put long enough becomes background (a parked box),
  unless the caller protects it (a person standing still).
* Readings below MIN_DISTANCE mean the window is blocked (hand, dirt). The
  background behind them is unknown, never erased.
* At depth edges the beam flips between two surfaces; a reading that matches a
  neighbouring ray's background is not foreground.
"""
import warnings

import numpy as np


MIN_DISTANCE = .12
MAX_DISTANCE = 49.

MIN_VALID_FRACTION = .2          # fewer valid rays: blinded / lockout scan
WARMUP_SCANS = 15
WARMUP_SECONDS = .4
BASE_TOLERANCE = .07             # m
RELATIVE_TOLERANCE = .015        # per metre of range
NOISE_FACTOR = 3.
DRIFT_RATE = .05                 # EMA for matching rays
FARTHER_PROMOTE_SCANS = 4        # surface removed -> farther range becomes background
NO_RETURN_PROMOTE_SCANS = 20     # surface vanished into "no return"
ABSORB_SECONDS = 15.             # new static object -> background
BLOCKED_RATE = .02
EDGE_JUMP = .3                   # m between neighbouring rays that marks a depth edge
CHANGE_THRESHOLD = .03           # m of reference change that counts as a new version


def valid_mask(distances):
    return (distances >= MIN_DISTANCE) & (distances <= MAX_DISTANCE)


class Background:
    def __init__(self):
        self.reference = None        # range per ray, inf = no return / unknown
        self.noise = None
        self.blocked_fraction = None
        self.version = 0             # increases when the reference changed noticeably
        self._warmup = []
        self._warmup_started = None
        self._farther = None
        self._near_since = None
        self._edges = None
        self._published = None

    @property
    def ready(self):
        return self.reference is not None

    def tolerance(self, ranges=None):
        base = self.reference if ranges is None else ranges
        base = np.where(np.isfinite(base), base, 0.)
        return BASE_TOLERANCE + RELATIVE_TOLERANCE * base + NOISE_FACTOR * self.noise

    def update(self, distances, now, protected=None):
        """Classify one scan. Returns (foreground, static) masks or None during warm-up."""
        distances = np.asarray(distances, dtype=float)
        valid = valid_mask(distances)
        blocked = distances < MIN_DISTANCE
        ranges = np.where(valid, distances, np.inf)
        if self.reference is None:
            self._warm_up(np.where(blocked, np.nan, ranges), now)
            return None

        self.blocked_fraction += BLOCKED_RATE * (blocked - self.blocked_fraction)
        known = np.isfinite(self.reference)
        tolerance = self.tolerance()
        with np.errstate(invalid='ignore'):
            delta = ranges - self.reference
        matches = valid & known & (np.abs(delta) <= tolerance)
        nearer = valid & ((known & (delta < -tolerance)) | ~known)

        padded = np.pad(self.reference, 1, constant_values=np.inf)
        neighbours = np.stack((padded[:-2], padded[2:]))
        with np.errstate(invalid='ignore'):
            near_neighbour = np.any(np.abs(ranges - neighbours) <= tolerance, axis=0)
        edge_match = self._edges & valid & near_neighbour & ~matches
        nearer &= ~edge_match
        farther = known & ~matches & ~edge_match & ~nearer & (
            (~valid & ~blocked) | (valid & (delta > tolerance)))

        self.reference[matches] += DRIFT_RATE * delta[matches]
        self.noise[matches] += DRIFT_RATE * (np.abs(delta[matches]) - self.noise[matches])

        self._farther = np.where(farther, self._farther + 1, 0)
        promote = (farther & valid & (self._farther >= FARTHER_PROMOTE_SCANS)) | \
                  (farther & ~valid & (self._farther >= NO_RETURN_PROMOTE_SCANS))
        self._set(promote, ranges)

        self._near_since = np.where(nearer, np.where(np.isnan(self._near_since), now, self._near_since), np.nan)
        absorb = nearer & (now - self._near_since >= ABSORB_SECONDS)
        if protected is not None:
            absorb &= ~protected
        self._set(absorb, ranges)
        self._near_since[absorb] = np.nan
        nearer &= ~absorb

        if np.any(promote | absorb):
            self._edges = self._edge_rays()
        self._bump_version()
        return nearer, matches | edge_match | absorb

    def _set(self, mask, ranges):
        if np.any(mask):
            self.reference[mask] = ranges[mask]
            self.noise[mask] = 0.
            self._farther[mask] = 0

    def _warm_up(self, ranges, now):
        if self._warmup_started is None:
            self._warmup_started = now
        self._warmup.append(ranges)
        if len(self._warmup) < WARMUP_SCANS or now - self._warmup_started < WARMUP_SECONDS:
            return
        stack = np.array(self._warmup)
        finite = np.where(np.isfinite(stack), stack, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            reference = np.nanpercentile(stack, 75, axis=0, method='higher')
            noise = np.nanmedian(np.abs(finite - np.nanmedian(finite, axis=0)), axis=0)
        self.reference = np.where(np.isnan(reference), np.inf, reference)
        self.noise = np.nan_to_num(noise, nan=0.)
        self.blocked_fraction = np.mean(np.isnan(stack), axis=0)
        n = stack.shape[1]
        self._farther = np.zeros(n, dtype=int)
        self._near_since = np.full(n, np.nan)
        self._edges = self._edge_rays()
        self._warmup.clear()
        self._bump_version(force=True)

    def _edge_rays(self):
        reference = np.where(np.isfinite(self.reference), self.reference, 1e3)
        jump = np.abs(np.diff(reference)) > EDGE_JUMP
        edges = np.zeros(len(reference), dtype=bool)
        edges[:-1] |= jump
        edges[1:] |= jump
        return edges

    def _bump_version(self, force=False):
        current = np.where(np.isfinite(self.reference), self.reference, -1.)
        if force or self._published is None or np.max(np.abs(current - self._published)) > CHANGE_THRESHOLD:
            self._published = current.copy()
            self.version += 1
