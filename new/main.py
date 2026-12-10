import argparse
import signal

from s3000.acquisition import Acquisition


def main():
    parser = argparse.ArgumentParser(description='S3000 people and object viewer')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--port', help='Read live scans from this serial port')
    source.add_argument('--replay', help='Read scans from a raw .bin recording')
    parser.add_argument('--baud', type=int, default=500000,
                        choices=(9600, 19200, 38400, 125000, 250000, 500000))
    args = parser.parse_args()

    from PyQt6.QtWidgets import QApplication
    from s3000.gui import ScanWindow

    mode = 'serial' if args.port else 'replay' if args.replay else 'demo'
    worker = Acquisition(mode=mode, port=args.port or '', baud=args.baud, replay=args.replay or '')
    app = QApplication([])
    window = ScanWindow(worker)
    window.show()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    signal.signal(signal.SIGTERM, lambda *_: window.close())
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
