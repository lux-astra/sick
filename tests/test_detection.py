import math
import unittest
from types import SimpleNamespace

import numpy as np

from s3000 import detection
from s3000.detection import PersonTracker
from s3000.detection_legacy import MissingReturnDetector

COUNT = 761
ANGLES = np.radians(-5 + np.arange(COUNT) * 190 / (COUNT - 1))
RATE = .04  # s per scan (25 Hz)


def room(angle):
    dx, dy = math.cos(angle), math.sin(angle)
    ranges = []
    if abs(dx) > 1e-9: ranges.append(5 / abs(dx))
    if dy > 1e-9: ranges.append(7 / dy)
    elif dy < -1e-9: ranges.append(1 / -dy)
    return min(ranges)


def circle_hit(angle, cx, cy, radius):
    dx, dy = math.cos(angle), math.sin(angle)
    projection = cx * dx + cy * dy
    disc = projection**2 - (cx**2 + cy**2 - radius**2)
    return projection - math.sqrt(disc) if projection > 0 and disc >= 0 else math.inf


def scan(circles=(), number=0, status=0, noise=.01, rng=np.random.default_rng(1), blinded=False):
    if blinded:
        distances = np.full(COUNT, .05)
    else:
        distances = np.array([min([room(a)] + [circle_hit(a, *c) for c in circles]) for a in ANGLES])
        distances += rng.normal(0, noise, COUNT)
    distances = np.round(distances, 2)
    return SimpleNamespace(number=number, status=status, distances=tuple(distances), angles=tuple(ANGLES))


def legs(x, y, phase):
    # Two 12 cm legs, 25 cm apart, swinging forward/back while walking.
    swing = .15 * math.sin(phase)
    return [(x - .12, y + swing, .06), (x + .12, y - swing, .06)]


class PersonTrackerTests(unittest.TestCase):
    def warm(self, detector, scans=15):
        for i in range(scans):
            detector.update(scan(number=i), i * RATE)
        self.assertIsNotNone(detector.reference)
        return scans * RATE

    def test_static_room_has_no_people(self):
        detector = PersonTracker(); t = self.warm(detector)
        for i in range(100):
            h = detector.update(scan(number=i), t + i * RATE)
            self.assertEqual(h.people, [])
            self.assertFalse(h.moving.any())
        self.assertGreater(h.stationary.mean(), .95)

    def test_walking_person_is_tracked(self):
        detector = PersonTracker(); t = self.warm(detector)
        for i in range(60):  # 1 m/s across the room at y = 3 m
            x = -2 + i * RATE
            h = detector.update(scan(legs(x, 3, i * .5)), t + i * RATE)
        self.assertEqual(len(h.people), 1)
        person = h.people[0]
        self.assertAlmostEqual(person.x, x, delta=.35)
        self.assertAlmostEqual(person.y, 3 - .06, delta=.3)
        self.assertAlmostEqual(person.speed, 1., delta=.4)
        self.assertTrue(h.moving.any())
        self.assertEqual(len(h.sectors), 1)

    def test_two_people_get_separate_tracks(self):
        detector = PersonTracker(); t = self.warm(detector)
        for i in range(60):
            a = legs(-2 + i * RATE, 2.5, i * .5)
            b = legs(2 - i * RATE, 5, i * .5 + 1)
            h = detector.update(scan(a + b), t + i * RATE)
        self.assertEqual(len(h.people), 2)
        self.assertEqual(len({p.id for p in h.people}), 2)

    def test_static_object_is_not_a_person_and_gets_absorbed(self):
        detector = PersonTracker(); t = self.warm(detector)
        box = [(1, 2, .2)]
        steps = int((detection.ABSORB_SECONDS + 1) / RATE)
        for i in range(steps):
            h = detector.update(scan(box), t + i * RATE)
            self.assertEqual(h.people, [])
        self.assertEqual(detector.missing_count, 0)

    def test_blinded_scan_is_ignored(self):
        detector = PersonTracker(); t = self.warm(detector)
        reference = detector.reference.copy()
        h = detector.update(scan(blinded=True), t)
        self.assertTrue(h.blinded)
        self.assertEqual(h.people, [])
        np.testing.assert_array_equal(detector.reference, reference)

    def test_hand_on_window_is_not_a_person(self):
        detector = PersonTracker(); t = self.warm(detector)
        for i in range(40):
            h = detector.update(scan([(.1 + .05 * math.sin(i / 3), .15, .08)]), t + i * RATE)
            self.assertEqual(h.people, [])

    def test_covered_window_does_not_erase_background(self):
        # Regression: rays reading < MIN_DISTANCE (hand on the window) used to be
        # treated as "no return" and erased the background behind them.
        detector = PersonTracker(); t = self.warm(detector)
        covered = (ANGLES > math.radians(60)) & (ANGLES < math.radians(120))
        for i in range(60):
            s = scan(number=i)
            s.distances = tuple(np.where(covered, .05, s.distances))
            detector.update(s, t + i * RATE)
        t += 60 * RATE
        for i in range(60):
            h = detector.update(scan(number=i), t + i * RATE)
            self.assertEqual(h.people, [])
        self.assertLess(detector.missing_count, 5)

    def test_person_present_during_warmup_does_not_poison_background(self):
        detector = PersonTracker()
        for i in range(15):
            detector.update(scan(legs(-2 + i * RATE * 3, 3, i)), i * RATE)
        t = 15 * RATE
        for i in range(60):
            h = detector.update(scan(legs(1 - i * RATE, 3, i * .5)), t + i * RATE)
        self.assertEqual(len(h.people), 1)

    def test_scan_length_change_resets(self):
        detector = PersonTracker(); self.warm(detector)
        short = SimpleNamespace(number=0, status=0, distances=(2.,) * 381,
                                angles=tuple(np.radians(-5 + np.arange(381) * .5)))
        h = detector.update(short, 10)
        self.assertEqual(len(h.moving), 381)
        self.assertIsNone(detector.reference)


class LegacyDetectorTests(unittest.TestCase):
    def test_legacy_backup_still_runs(self):
        detector = MissingReturnDetector()
        for i in range(10):
            h = detector.update(scan(number=i), i * .2)
        self.assertIsNotNone(detector.reference)
        self.assertEqual(len(h.moving), COUNT)


if __name__ == '__main__':
    unittest.main()
