import os
import pty
import random
import struct
import tempfile
import time
import unittest
from pathlib import Path
from s3000.protocol import StreamDecoder, decode, crc16
from s3000.simulator import make_frame
from s3000.acquisition import Acquisition


class ProtocolTests(unittest.TestCase):
    def test_independent_crc_vectors(self):
        self.assertEqual(crc16(b'123456789'),0x29b1)
        # Published SICK token telegram example, calculation only (never sent).
        self.assertEqual(crc16(bytes.fromhex('19 00 00 05 ff 07 07 0f')),0xd09f)

    def test_distances_and_flags(self):
        frame=bytearray(make_frame(279))
        frame[24:26]=struct.pack('<H',0xe3e8)
        frame[-2:]=struct.pack('<H',crc16(frame[4:-2]))
        scan=decode(frame)
        self.assertEqual(scan.number,279)
        self.assertEqual(scan.distances[0],10)
        self.assertEqual(scan.flags[0],7)
        self.assertAlmostEqual(scan.angles[0],-5*3.141592653589793/180)
        self.assertAlmostEqual(scan.angles[-1],185*3.141592653589793/180)

    def test_fragmented_and_combined(self):
        data=b'junk'+b''.join(make_frame(i,381 if i%2 else 761,0x102 if i%2 else 0x103) for i in range(10))
        decoder=StreamDecoder(); scans=[]; rng=random.Random(7)
        while data:
            n=rng.randint(1,117); scans.extend(decoder.feed(data[:n])); data=data[n:]
        self.assertEqual([s.number for s in scans],list(range(10)))

    def test_crc_error_resync(self):
        bad=bytearray(make_frame());bad[100]^=1
        d=StreamDecoder();result=d.feed(bytes(bad)+make_frame(2))
        self.assertEqual([s.number for s in result],[2]);self.assertGreater(d.stats['crc_errors'],0)

    def test_damaged_length_resync(self):
        bad=bytearray(make_frame());bad[6:8]=struct.pack('>H',2000)
        d=StreamDecoder();result=d.feed(bytes(bad)+make_frame(3))
        self.assertEqual([s.number for s in result],[3])

    def test_unknown_version_and_partial_scan(self):
        d=StreamDecoder()
        self.assertEqual(d.feed(make_frame(version=0x104)+make_frame(count=100)),[])
        self.assertEqual(d.stats['unsupported'],2)

    def test_bounded_noise(self):
        d=StreamDecoder();d.feed(b'x'*100000)
        self.assertLessEqual(len(d.buffer),5)
        d.feed(bytes(100000));self.assertLess(len(d.buffer),10)

    def test_capture_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            path=str(Path(temp)/'demo.bin')
            w=Acquisition(record=path,pace=.01);w.start();time.sleep(.15);w.stop()
            self.assertGreater(w.snapshot()['stats']['scans'],0)
            r=Acquisition('replay',replay=path,pace=0);r.start();r.thread.join(2)
            self.assertEqual(r.snapshot()['stats']['scans'],w.snapshot()['stats']['scans'])
            self.assertIn('"synthetic": true',Path(path+'.json').read_text())

    def test_serial_pty_receive_and_unplug(self):
        master,slave=pty.openpty();w=Acquisition('serial',port=os.ttyname(slave))
        try:
            w.start();time.sleep(.15)
            os.write(master,make_frame(42));time.sleep(.2)
            self.assertEqual(w.snapshot()['scan'].number,42)
            os.set_blocking(master,False)
            with self.assertRaises(BlockingIOError):os.read(master,1024)  # No transmitted commands.
            os.close(master);master=None;w.thread.join(2)
            self.assertEqual(w.snapshot()['state'],'Fehler')
        finally:
            w.stop();os.close(slave)
            if master is not None:os.close(master)


if __name__=='__main__':unittest.main()
