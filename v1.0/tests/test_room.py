import math
import unittest

import numpy as np

from s3000 import room
from tests.test_detection import ANGLES, RATE, scan
from s3000.detection import PersonTracker


def room_reference():
    # Same synthetic room as test_detection: walls at x=±5, y=7, y=-1.
    return np.array(scan(noise=0).distances)


class RoomModelTests(unittest.TestCase):
    def test_walls_of_rectangular_room(self):
        model = room.build(room_reference(), ANGLES)
        self.assertEqual(len(model.segments), 3)
        xs = sorted(round((s.x1 + s.x2) / 2) for s in model.segments)
        self.assertEqual(xs, [-5, 0, 5])
        back = [s for s in model.segments if abs(s.y1 - 7) < .05 and abs(s.y2 - 7) < .05]
        self.assertEqual(len(back), 1)
        self.assertAlmostEqual(back[0].length, 10, delta=.1)
        self.assertEqual(model.objects, [])

    def test_post_becomes_static_object(self):
        distances = np.array(scan([(1, 3, .1)], noise=0).distances)
        model = room.build(distances, ANGLES)
        self.assertEqual(len(model.objects), 1)
        self.assertAlmostEqual(model.objects[0].x, 1, delta=.1)
        self.assertAlmostEqual(model.objects[0].y, 2.95, delta=.1)

    def test_blind_sector_and_visibility(self):
        reference = room_reference()
        blocked = np.zeros(len(ANGLES))
        blocked[(ANGLES > math.radians(10)) & (ANGLES < math.radians(30))] = 1.
        model = room.build(reference, ANGLES, blocked)
        self.assertEqual(len(model.blind_sectors), 1)
        start, end = np.degrees(model.blind_sectors[0])
        self.assertAlmostEqual(start, 10, delta=.5); self.assertAlmostEqual(end, 30, delta=.5)
        poly = model.visibility
        self.assertEqual(len(poly), len(ANGLES) + 2)
        np.testing.assert_allclose(poly[0], [0, 0]); np.testing.assert_allclose(poly[-1], [0, 0])
        reach = np.linalg.norm(poly[1:-1], axis=1)
        self.assertTrue(np.all(reach[blocked == 1] <= room.BLIND_RANGE + 1e-9))
        np.testing.assert_allclose(reach[blocked == 0], reference[blocked == 0])

    def test_no_return_reaches_far(self):
        reference = room_reference(); reference[100:110] = np.inf
        model = room.build(reference, ANGLES)
        self.assertTrue(np.all(np.linalg.norm(model.visibility[101:111], axis=1) >= 48))


class TrackerRoomTests(unittest.TestCase):
    def test_room_available_after_warmup(self):
        detector = PersonTracker()
        for i in range(15):
            detector.update(scan(number=i), i * RATE)
        self.assertIsNotNone(detector.room)
        self.assertEqual(len(detector.room.segments), 3)

    def test_rotated_scanner_triggers_relearn(self):
        detector = PersonTracker()
        for i in range(15):
            detector.update(scan(number=i), i * RATE)
        t = 15 * RATE
        rotated = scan(noise=0)
        rotated.distances = tuple(np.roll(np.array(rotated.distances), 40))   # ~10° turn
        for i in range(int(2 / RATE)):
            detector.update(rotated, t + i * RATE)
        self.assertEqual(detector.relearns, 1)
        for i in range(30):
            h = detector.update(rotated, t + 3 + i * RATE)
        self.assertIsNotNone(detector.room)
        self.assertEqual(h.people, [])


if __name__ == '__main__':
    unittest.main()
