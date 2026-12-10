import os
import pty
import random
import struct
import tempfile
import time
import unittest
from pathlib import Path

from s3000.acquisition import Acquisition
from s3000.protocol import StreamDecoder, crc16, decode
from s3000.simulator import demo_scene, make_frame


class ProtocolTests(unittest.TestCase):
    def test_independent_crc_vectors(self):
        self.assertEqual(crc16(b'123456789'), 0x29b1)
        # Published SICK token telegram example, calculation only (never sent).
        self.assertEqual(crc16(bytes.fromhex('19 00 00 05 ff 07 07 0f')), 0xd09f)

    def test_distances_and_flags(self):
        frame = bytearray(make_frame(279))
        frame[24:26] = struct.pack('<H', 0xe3e8)
        frame[-2:] = struct.pack('<H', crc16(frame[4:-2]))
        scan = decode(frame)
        self.assertEqual(scan.number, 279)
        self.assertEqual(scan.distances[0], 10)
        self.assertEqual(scan.flags[0], 7)
        self.assertAlmostEqual(scan.angles[0], -5 * 3.141592653589793 / 180)
        self.assertAlmostEqual(scan.angles[-1], 185 * 3.141592653589793 / 180)

    def test_fragmented_and_combined(self):
        data = b'junk' + b''.join(make_frame(i, 381 if i % 2 else 761, 0x102 if i % 2 else 0x103) for i in range(10))
        decoder, scans, rng = StreamDecoder(), [], random.Random(7)
        while data:
            n = rng.randint(1, 117)
            scans.extend(decoder.feed(data[:n]))
            data = data[n:]
        self.assertEqual([s.number for s in scans], list(range(10)))

    def test_crc_error_resync(self):
        bad = bytearray(make_frame())
        bad[100] ^= 1
        d = StreamDecoder()
        self.assertEqual([s.number for s in d.feed(bytes(bad) + make_frame(2))], [2])
        self.assertGreater(d.stats['crc_errors'], 0)

    def test_damaged_length_resync(self):
        bad = bytearray(make_frame())
        bad[6:8] = struct.pack('>H', 2000)
        self.assertEqual([s.number for s in StreamDecoder().feed(bytes(bad) + make_frame(3))], [3])

    def test_unknown_version_and_partial_scan(self):
        d = StreamDecoder()
        self.assertEqual(d.feed(make_frame(version=0x104) + make_frame(count=100)), [])
        self.assertEqual(d.stats['unsupported'], 2)

    def test_bounded_noise(self):
        d = StreamDecoder()
        d.feed(b'x' * 100000)
        self.assertLessEqual(len(d.buffer), 5)
        d.feed(bytes(100000))
        self.assertLess(len(d.buffer), 10)


class AcquisitionTests(unittest.TestCase):
    def test_replay_is_paced_and_processed(self):
        scene = demo_scene()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'demo.bin'
            path.write_bytes(b''.join(scene.frame(n) for n in range(60)))
            worker = Acquisition('replay', replay=str(path), speed=4.)
            started = time.monotonic()
            worker.start()
            worker.thread.join(5)
            elapsed = time.monotonic() - started
            snap = worker.snapshot()
        self.assertTrue(snap.finished)
        self.assertEqual(snap.stats['scans'], 60)
        self.assertEqual(snap.scan.number, 59)
        self.assertAlmostEqual(snap.result.time, 60 * .03, places=6)    # scan-period timestamps
        self.assertGreater(elapsed, 60 * .03 / 4 * .8)                    # paced, not instant

    def test_reset_starts_a_new_detector(self):
        worker = Acquisition('demo')
        worker.start()
        time.sleep(.8)
        first = worker.detector
        worker.reset()
        time.sleep(.2)
        worker.stop()
        self.assertIsNot(worker.detector, first)
        self.assertFalse(worker.snapshot().result.ready)

    def test_serial_pty_receive_never_transmits_and_unplug(self):
        master, slave = pty.openpty()
        worker = Acquisition('serial', port=os.ttyname(slave))
        try:
            worker.start()
            time.sleep(.15)
            os.write(master, make_frame(42))
            time.sleep(.3)
            self.assertEqual(worker.snapshot().scan.number, 42)
            os.set_blocking(master, False)
            with self.assertRaises(BlockingIOError):
                os.read(master, 1024)            # nothing was sent to the scanner
            os.close(master)
            master = None
            worker.thread.join(2)
            self.assertEqual(worker.snapshot().state, 'Fehler')
        finally:
            worker.stop()
            os.close(slave)
            if master is not None:
                os.close(master)

    def test_record_saves_the_raw_stream_for_replay(self):
        import tempfile
        master, slave = pty.openpty()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'rec.bin')
            worker = Acquisition('serial', port=os.ttyname(slave), record=path)
            frames = make_frame(7) + make_frame(8)
            try:
                worker.start()
                time.sleep(.15)
                os.write(master, frames)
                time.sleep(.3)
            finally:
                worker.stop()
                os.close(master)
                os.close(slave)
            with open(path, 'rb') as f:
                self.assertEqual(f.read(), frames)
            self.assertEqual([s.number for s in StreamDecoder().feed(open(path, 'rb').read())], [7, 8])


if __name__ == '__main__':
    unittest.main()
