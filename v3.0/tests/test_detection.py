import unittest
from types import SimpleNamespace

import numpy as np

from s3000.detection import Detector
from s3000.simulator import SCAN_PERIOD, Scene, Walker, demo_scene


def run(scene, seconds, detector=None, modify=None):
    """Feed a scene to a detector; yield (t, result, truth) per scan."""
    detector = detector or Detector()
    angles = tuple(scene.angles)
    for n in range(int(seconds / SCAN_PERIOD)):
        t = n * SCAN_PERIOD
        ranges, owner = scene.ranges(t, with_owner=True)
        if modify:
            ranges = modify(t, ranges)
        scan = SimpleNamespace(distances=tuple(np.round(ranges, 2)), angles=angles, status=0, number=n)
        yield t, detector.update(scan, t), scene.truth(t, owner)


def nearest(people, centre):
    return min(((np.hypot(p.x - centre[0], p.y - centre[1]), p) for p in people),
               default=(np.inf, None), key=lambda e: e[0])


class DetectorTests(unittest.TestCase):
    def test_empty_room_and_clutter_have_no_people(self):
        chair = [(1.6 + dx, 4.2 + dy, .015) for dx in (0, .42) for dy in (0, .42)]
        scene = Scene(posts=[(-2.8, 2.4, .11), (2.7, 2., .1), *chair, (-1, 3, .2, 5.), (2, 5.5, .06, 8., 20.)])
        for t, result, _ in run(scene, 25):
            self.assertEqual(result.people, [], f'false person at t={t:.2f}')

    def test_walking_person_is_found_quickly_and_accurately(self):
        scene = Scene(walkers=[Walker([(-4, 3), (4, 3)], speed=1., start=1.)])
        found, errors = None, []
        for t, result, truth in run(scene, 8):
            if truth and truth[0][2]:
                distance, person = nearest(result.people, truth[0][1])
                if distance < .5:
                    found = found or t
                    errors.append(distance)
        self.assertIsNotNone(found)
        self.assertLess(found - 1., 1.)                 # within a second of entering
        self.assertLess(np.mean(errors), .1)

    def test_demo_people_keep_their_ids_through_occlusion(self):
        ids = {}
        for t, result, truth in run(demo_scene(), 30):
            for k, centre, _ in truth:
                distance, person = nearest(result.people, centre)
                if distance < .5:
                    ids.setdefault(k, set()).add(person.id)
        self.assertEqual(set(ids), {0, 1})
        self.assertEqual([len(v) for v in ids.values()], [1, 1])

    def test_person_who_stops_stays_tracked(self):
        scene = Scene(walkers=[Walker([(-4, 3), (0, 3)], speed=1., start=1., pauses={1: 15.})])
        shown = [len(r.people) for t, r, _ in run(scene, 18) if 7 < t < 18]   # standing still from t = 5 s
        self.assertGreater(np.mean(shown), .97)

    def test_people_walking_close_together_stay_apart(self):
        # Two people 65 cm apart, walking side by side, with real-data dropouts and edge flicker.
        scene = Scene(walkers=[Walker([(-4, 3), (4, 3)], speed=.9, start=1.),
                               Walker([(-4, 3.65), (4, 3.65)], speed=.9, start=1.)],
                      noise=.012, dropout=.03, person_dropout=.08, edge_flicker=.25, outliers=.01)
        ids = [set(), set()]
        hits = total = 0
        for t, result, truth in run(scene, 9):
            if t < 2.5:
                continue
            for k, centre, visible in truth:
                if not visible:
                    continue
                total += 1
                distance, person = nearest(result.people, centre)
                if distance < .3:
                    hits += 1
                    ids[k].add(person.id)
        self.assertGreater(hits / total, .9)
        self.assertEqual([len(i) for i in ids], [1, 1], ids)
        self.assertFalse(ids[0] & ids[1])

    def test_briefly_lost_person_comes_back_with_the_same_id(self):
        scene = Scene(walkers=[Walker([(-4, 3), (4, 3)], speed=1., start=1.)])
        empty = Scene()
        hidden = (4., 5.2)                   # e.g. something dark: no returns from the person

        def modify(t, ranges):
            return empty.ranges(t) if hidden[0] <= t < hidden[1] else ranges

        before = after = None
        for t, result, truth in run(scene, 8, modify=modify):
            if not truth:
                continue
            distance, person = nearest(result.people, truth[0][1])
            if 3.5 < t < hidden[0] and distance < .3:
                before = person.id
            if hidden[1] + .5 < t and distance < .3:
                after = person.id
            if hidden[0] + 1.1 < t < hidden[1]:
                self.assertEqual(result.people, [], 'marker should be gone while nothing is seen')
        self.assertIsNotNone(before)
        self.assertEqual(after, before)

    def test_blinded_scans_are_skipped(self):
        scene = Scene()
        detector = Detector()
        list(run(scene, 2, detector))
        reference = detector.background.reference.copy()
        blinded = list(run(scene, .5, detector, modify=lambda t, r: np.full_like(r, .05)))
        self.assertTrue(all(result.blinded for _, result, _ in blinded))
        np.testing.assert_array_equal(detector.background.reference, reference)

    def test_covered_window_does_not_create_people(self):
        scene = Scene()
        covered = (scene.angles > np.radians(60)) & (scene.angles < np.radians(120))
        detector = Detector()
        list(run(scene, 2, detector))
        list(run(scene, 3, detector, modify=lambda t, r: np.where(covered, .05, r)))
        for _, result, _ in run(scene, 3, detector):
            self.assertEqual(result.people, [])

    def test_hand_at_the_window_is_not_a_person(self):
        scene = Scene()
        detector = Detector()
        list(run(scene, 2, detector))
        def hand(t, r):
            r = r.copy()
            r[150:200] = .2 + .05 * np.sin(t * 6)
            return r
        for _, result, _ in run(scene, 4, detector, modify=hand):
            self.assertEqual(result.people, [])


if __name__ == '__main__':
    unittest.main()
