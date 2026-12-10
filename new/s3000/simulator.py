"""Synthetic room. Output is clearly simulated, never a device recording."""
import math
import struct
from .protocol import crc16


STATIC_OBJECTS = ((-2.8, 2.4, .11), (2.7, 2.0, .10), (0.2, 5.2, .11))


def make_frame(number=0, count=761, version=0x103, *, include_object=True):
    words = []
    obstacles = STATIC_OBJECTS
    if include_object:
        person = (1.6 * math.sin((number - 20) / 24), 3.0, .55)
        obstacles += (person,)
    for i in range(count):
        a = math.radians(-5 + i * 190 / (count - 1))
        dx, dy = math.cos(a), math.sin(a)
        ranges = []
        if abs(dx) > 1e-9:
            ranges.append(5 / abs(dx))
        if dy > 1e-9:
            ranges.append(7 / dy)
        elif dy < -1e-9:
            ranges.append(-1 / dy)
        for cx, cy, radius in obstacles:
            projection = cx * dx + cy * dy
            disc = projection**2 - (cx**2 + cy**2 - radius**2)
            if projection > 0 and disc >= 0:
                ranges.append(projection - math.sqrt(disc))
        r = min(ranges)
        words.append(min(8191, max(1, round(r * 100))))
    size = 26 + count * 2
    frame = bytes(6) + struct.pack('>H', (size - 4) // 2) + b'\xff\x07'
    frame += struct.pack('<HHIH', version, 0, number & 0xffffffff, 0)
    frame += b'\xbb\xbb\x11\x11' + struct.pack(f'<{count}H', *words)
    return frame + struct.pack('<H', crc16(frame[4:]))
