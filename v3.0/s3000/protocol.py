"""SICK 8015792/YY12, sections 4.4 and 6: S3000 continuous output.

Deliberately excludes S300, Expert formats, request/reply and partial sectors.
No serial writes, configuration commands, or safety control are implemented.
"""
from dataclasses import dataclass
from collections import Counter
import binascii
from functools import cached_property, lru_cache
import math
import struct

SYNC = bytes(6)
MAX_FRAME = 4096


def crc16(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xffff)


@lru_cache(maxsize=2)
def scan_angles(count):
    # Scanner coordinates: -5 ... 185 degrees. Full scans only.
    return tuple(math.radians(-5 + i * 190 / (count - 1)) for i in range(count))


@dataclass(frozen=True)
class Scan:
    number: int
    telegram: int
    version: int
    status: int
    address: int
    words: tuple[int, ...]

    @cached_property
    def distances(self):
        return tuple((word & 0x1fff) / 100.0 for word in self.words)

    @property
    def flags(self):
        return tuple(word >> 13 for word in self.words)

    @property
    def angles(self):
        return scan_angles(len(self.words))

    def points(self):
        return tuple((r * math.cos(a), r * math.sin(a)) for r, a in zip(self.distances, self.angles))


class UnsupportedFrame(ValueError):
    pass


def decode(frame: bytes) -> Scan:
    if len(frame) < 26 or frame[:6] != SYNC:
        raise ValueError('invalid telegram header')
    if int.from_bytes(frame[6:8], 'big') * 2 + 4 != len(frame):
        raise ValueError('invalid telegram length')
    if crc16(frame[4:-2]) != int.from_bytes(frame[-2:], 'little'):
        raise ValueError('CRC mismatch')
    version, status, number, telegram = struct.unpack_from('<HHIH', frame, 10)
    if frame[8] != 0xff or frame[9] != 7:
        raise UnsupportedFrame('only a directly connected standalone/host scanner (address 7) is supported')
    if version not in (0x102, 0x103):
        raise UnsupportedFrame(f'unknown protocol version 0x{version:04x}')
    if frame[20:24] != b'\xbb\xbb\x11\x11':
        raise UnsupportedFrame('not a plain distance block BBBB / measuring range 1111')
    count = (len(frame) - 26) // 2
    if count not in (381, 761):
        raise UnsupportedFrame(f'{count} values: only complete 190° scans with 381/761 points are supported')
    words = struct.unpack_from(f'<{count}H', frame, 24)
    return Scan(number, telegram, version, status, frame[9], words)


class StreamDecoder:
    """Incremental framing, bounded storage, CRC-gated resynchronization."""
    def __init__(self):
        self.buffer = bytearray()
        self.stats = Counter()
        self.last_error = ''

    def feed(self, data: bytes):
        self.stats['bytes'] += len(data)
        self.buffer.extend(data)
        scans = []
        while len(self.buffer) >= 10:
            index = self.buffer.find(SYNC)
            if index < 0:
                self.stats['discarded'] += len(self.buffer) - 5
                del self.buffer[:-5]
                break
            if index:
                self.stats['discarded'] += index
                del self.buffer[:index]
            if len(self.buffer) < 10:
                break
            size = int.from_bytes(self.buffer[6:8], 'big') * 2 + 4
            if not 26 <= size <= MAX_FRAME or self.buffer[8] != 0xff:
                del self.buffer[0]
                self.stats['framing_errors'] += 1
                continue
            if len(self.buffer) < size:
                # A damaged length must not hide a subsequent complete valid frame.
                found = False
                pos = self.buffer.find(SYNC, 1)
                while 0 < pos <= len(self.buffer) - 10:
                    end = pos + int.from_bytes(self.buffer[pos+6:pos+8], 'big') * 2 + 4
                    if pos + 26 <= end <= len(self.buffer) and crc16(self.buffer[pos+4:end-2]) == int.from_bytes(self.buffer[end-2:end], 'little'):
                        self.stats['discarded'] += pos
                        del self.buffer[:pos]
                        found = True
                        break
                    pos = self.buffer.find(SYNC, pos + 1)
                if found:
                    continue
                break
            frame = bytes(self.buffer[:size])
            if crc16(frame[4:-2]) != int.from_bytes(frame[-2:], 'little'):
                self.stats['crc_errors'] += 1
                self.last_error = 'CRC-Fehler: Baudrate, Pegel, Verkabelung prüfen'
                del self.buffer[0]
                continue
            del self.buffer[:size]
            self.stats['frames'] += 1
            try:
                scans.append(decode(frame))
                self.stats['scans'] += 1
            except UnsupportedFrame as e:
                self.stats['unsupported'] += 1
                self.last_error = str(e)
        return scans
