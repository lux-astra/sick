import unittest

import numpy as np

from s3000 import room
from s3000.simulator import Scene


def reference(scene):
    return np.median([scene.ranges(t) for t in np.arange(0, 1, .03)], axis=0)


class RoomTests(unittest.TestCase):
    def test_rectangular_room_with_exact_corners(self):
        scene = Scene(noise=.005)
        model = room.build(reference(scene), scene.angles)
        self.assertEqual(len(model.segments), 3)
        ends = np.array([p for s in model.segments for p in (s.start, s.end)])
        for corner in ((5, 7), (-5, 7)):
            self.assertLess(np.min(np.linalg.norm(ends - corner, axis=1)), .05)

    def test_wall_behind_a_post_is_bridged_dashed(self):
        scene = Scene(posts=[(0., 3.5, .2)], noise=.005)
        model = room.build(reference(scene), scene.angles)
        back = [s for s in model.segments if abs(s.y1 - 7) < .05 and abs(s.y2 - 7) < .05]
        self.assertEqual(len(back), 2)                      # the post's shadow splits the wall
        bridges = [h for h in model.hidden if abs(h.y1 - 7) < .05 and abs(h.y2 - 7) < .05]
        self.assertEqual(len(bridges), 1)
        self.assertLess(abs(bridges[0].x1 + bridges[0].x2), .2)    # centred behind the post

    def test_posts_become_circles(self):
        scene = Scene(posts=[(-2.8, 2.4, .11), (2.7, 2.0, .10)], noise=.005)
        model = room.build(reference(scene), scene.angles)
        self.assertEqual(len(model.objects), 2)
        for obj in model.objects:
            self.assertTrue(obj.round)
            truth = min(((x, y, r) for x, y, r in scene.posts), key=lambda p: np.hypot(p[0] - obj.x, p[1] - obj.y))
            self.assertLess(np.hypot(truth[0] - obj.x, truth[1] - obj.y), .03)
            self.assertAlmostEqual(obj.radius, truth[2], delta=.02)

    def test_square_box_is_an_outline_not_a_circle(self):
        scene = Scene(noise=.003)
        ranges = reference(scene)
        # A 30 cm square box face-on at 3 m.
        x = ranges * np.cos(scene.angles)
        face = (np.abs(x) < .15)
        with np.errstate(divide='ignore'):
            ranges = np.where(face, 3. / np.sin(scene.angles), ranges)
        model = room.build(ranges, scene.angles)
        self.assertEqual(len(model.objects), 1)
        self.assertFalse(model.objects[0].round)

    def test_lines_stay_put_when_noise_changes(self):
        scene = Scene(noise=.005)
        first = room.build(reference(scene), scene.angles)
        jittered = reference(scene) + np.random.default_rng(3).normal(0, .004, len(scene.angles))
        second = room.build(jittered, scene.angles, previous=first)
        self.assertEqual([(s.x1, s.y1, s.x2, s.y2) for s in second.segments],
                         [(s.x1, s.y1, s.x2, s.y2) for s in first.segments])

    def test_blind_sector(self):
        scene = Scene()
        blocked = np.zeros(len(scene.angles))
        blocked[(scene.angles > np.radians(10)) & (scene.angles < np.radians(30))] = 1.
        model = room.build(reference(scene), scene.angles, blocked)
        self.assertEqual(len(model.blind_sectors), 1)
        self.assertTrue(np.all(model.reach[blocked == 1] <= room.BLIND_RANGE))


if __name__ == '__main__':
    unittest.main()
