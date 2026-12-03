"""Legacy detector (reference-sector method), kept unchanged as a rollback option.

Select it with `python -m s3000 --detector legacy`.
"""
from dataclasses import dataclass

import numpy as np


MIN_DISTANCE = .12
MAX_DISTANCE = 49.
MIN_CHANGED_RAYS = 6
MIN_SECTOR_WIDTH = np.deg2rad(2)
RANGE_TOLERANCE = .12


@dataclass
class ScanHighlights:
    stationary: np.ndarray
    moving: np.ndarray
    sectors: list[tuple[float, float, float]]


class MissingReturnDetector:
    """Find regions where previously measured surfaces are missing."""

    def __init__(self):
        self.samples = []
        self.started_at = None
        self.reference = None
        self.reference_near = None
        self.reference_far = None
        self.empty_reference = None
        self.angles = None
        self.previous = []
        self.last_at = None
        self.missing_count = 0
        self.cluster_count = 0

    def update(self, scan, received_at):
        distances = np.asarray(scan.distances)
        valid = (distances >= MIN_DISTANCE) & (distances <= MAX_DISTANCE)
        if self.reference is not None and len(self.reference) != len(distances):
            self.__init__()
        if self.samples and len(self.samples[0]) != len(distances):
            self.__init__()

        stationary = np.zeros(len(distances), dtype=bool)
        moving = stationary.copy()
        if self.reference is None:
            if self.started_at is None:
                self.started_at = received_at
            # Keep missing returns separate from actual range readings.
            self.samples.append(np.where(valid, distances, np.inf))
            if len(self.samples) >= 5 and received_at - self.started_at >= 1.2:
                ordered = np.sort(self.samples, axis=0)
                self.reference = ordered[len(ordered) // 2]
                self.reference_near = ordered[len(ordered) // 4]
                self.reference_far = ordered[3 * len(ordered) // 4]
                self.empty_reference = np.mean(~np.isfinite(ordered), axis=0) >= .9
                self.angles = np.asarray(scan.angles)
                self.samples.clear()
            return ScanHighlights(stationary, moving, [])

        # A nearer hit hides the old surface. Compare against both quartiles
        # so normal variation around the reference does not count as a change.
        no_return = (distances == 0) | (distances > MAX_DISTANCE)
        known = np.isfinite(self.reference_far)
        nearer = valid & (distances < self.reference_near - RANGE_TOLERANCE)
        farther = valid & (distances > self.reference_far + RANGE_TOLERANCE)
        stationary = known & valid & ~nearer & ~farther
        missing = known & (no_return | nearer | farther)

        # A few neighboring hits at a similar distance form a new surface.
        foreground = np.flatnonzero((known & nearer) | (self.empty_reference & valid))
        foreground_splits = np.flatnonzero(
            (np.diff(foreground) > 2) | (np.abs(np.diff(distances[foreground])) > .25)
        ) + 1
        for group in np.split(foreground, foreground_splits):
            if len(group) >= 3:
                moving[group] = True

        indices = np.flatnonzero(missing)
        self.missing_count = len(indices)
        splits = np.flatnonzero(np.diff(indices) > 2) + 1
        candidates = []
        for group in np.split(indices, splits):
            if len(group) < MIN_CHANGED_RAYS:
                continue
            first, last = group[0], group[-1]
            start, end = self.angles[first], self.angles[last]
            if end - start < MIN_SECTOR_WIDTH or len(group) / (last - first + 1) < .7:
                continue
            radius = float(np.max(self.reference[group]))
            candidates.append((float(start), float(end), radius))

        # Match the angular sector so a sudden change in background depth
        # doesn't break confirmation as the object moves across the scan.
        recent = self.last_at is not None and received_at - self.last_at <= .35
        previous = self.previous if recent else []
        self.previous = candidates
        self.last_at = received_at
        self.cluster_count = len(candidates)
        sectors = [
            (start, end, radius)
            for start, end, radius in candidates
            if any(start <= old_end + MIN_SECTOR_WIDTH and old_start <= end + MIN_SECTOR_WIDTH
                   for old_start, old_end, _ in previous)
        ]
        return ScanHighlights(stationary, moving, sectors)
