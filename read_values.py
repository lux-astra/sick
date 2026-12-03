"""Receive CRC-checked S3000 full distance scans from the RS422 adapter."""
import argparse
import json
import sys
import time
from contextlib import ExitStack

import serial
from s3000.protocol import StreamDecoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='RS422 adapter, not the CDS service cable')
    parser.add_argument('--baud', type=int, choices=[9600, 19200, 38400, 125000, 250000, 500000], default=38400)
    parser.add_argument('--output', help='Create a new JSON Lines file; existing files are preserved')
    parser.add_argument('--timeout', type=float, default=10, help='Exit after this many seconds without a valid scan')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    decoder = StreamDecoder()
    try:
        with ExitStack() as stack:
            out = stack.enter_context(open(args.output, 'x', encoding='utf-8')) if args.output else sys.stdout
            port = serial.Serial(port=None, baudrate=args.baud, timeout=0.2, exclusive=True,
                                 bytesize=8, parity='N', stopbits=1,
                                 xonxoff=False, rtscts=False, dsrdtr=False)
            port.dtr = False
            port.rts = False
            port.port = args.port
            stack.callback(port.close)
            port.open()
            last_scan = time.monotonic()
            while True:
                for scan in decoder.feed(port.read(4096)):
                    last_scan = time.monotonic()
                    record = dict(received_unix=time.time(), scan_number=scan.number,
                                  telegram=scan.telegram, status=scan.status,
                                  distances_m=scan.distances, angles_rad=scan.angles,
                                  flags=scan.flags, points_m=scan.points())
                    print(json.dumps(record), file=out, flush=True)
                    if args.output:
                        print(f'Scan {scan.number}: {len(scan.words)} points', file=sys.stderr)
                if time.monotonic() - last_scan > args.timeout:
                    print(f'No valid scan for {args.timeout:g}s. Stats: {dict(decoder.stats)}. '
                          f'{decoder.last_error} Check continuous output, baud rate and RS422 adapter.', file=sys.stderr)
                    return 1
    except KeyboardInterrupt:
        return 0
    except (OSError, serial.SerialException) as exc:
        print(f'Reader error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
