"""S3000 viewer: people and room from a SICK S3000 safety laser scanner.

Sources (default: simulation):
  --port PATH|auto     live scans from the RS422 adapter
  --replay FILE        raw .bin recording
  --record FILE        with --port: also save the raw stream (replay it later with --replay)

Launch modes:
  normal (default)     only the view, no buttons
  --controls           toolbar: reset, settings, pause, fit view, view distance slider

  --range METRES       view distance; missing or invalid = maximum (automatic zoom)
"""
import argparse
import math
import os
import signal
import sys


def replay_speed(text):
    try:
        value = float(text.replace(',', '.'))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number")
    if not math.isfinite(value) or value <= 0 or value > 100:
        raise argparse.ArgumentTypeError(f"'{text}' must be between 0 and 100 (1 = real time)")
    return value


def check_source(port, replay, record=None):
    """Return an error message if the chosen port or recording cannot be used."""
    if record:
        if not port:
            return '--record needs a live scanner (--port).'
        folder = os.path.dirname(os.path.abspath(record))
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            pass
        if os.path.isdir(record) or not os.path.isdir(folder) or not os.access(folder, os.W_OK):
            return f"Cannot write recording '{record}' (missing folder or no permission)."
    if replay:
        if not os.path.isfile(replay):
            return f"Recording '{replay}' not found."
        if not os.access(replay, os.R_OK):
            return f"Recording '{replay}' is not readable (check permissions)."
    if port:
        if not os.path.exists(port):
            return (f"Port '{port}' does not exist. Is the adapter plugged in? "
                    "Available ports: ./start.sh --list-ports  (or --port auto)")
        if not os.access(port, os.R_OK | os.W_OK):
            return (f"No permission for '{port}'. Add your user to the uucp (Arch) or dialout (Debian/Ubuntu) group "
                    "and log in again (see README).")
    return None


def build_parser():
    parser = argparse.ArgumentParser(
        description='S3000 people and room viewer',
        epilog='Examples:  ./start.sh --port auto   ·   ./start.sh --controls --range 8   ·   ./start.sh --list-ports')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--port', help="serial port of the RS422 adapter, or 'auto'")
    source.add_argument('--replay', metavar='FILE', help='play a raw recording (.bin)')
    parser.add_argument('--record', metavar='FILE',
                        help='with --port: save the raw scanner stream to FILE (appends; play with --replay)')
    parser.add_argument('--baud', type=int, default=500000,
                        choices=(9600, 19200, 38400, 125000, 250000, 500000),
                        help='baud rate as configured in the scanner (default 500000)')
    parser.add_argument('--range', dest='view_range', metavar='METRES',
                        help='view distance in metres (0.5–49). Missing or invalid: maximum')
    parser.add_argument('--controls', action='store_true',
                        help='show controls (reset, settings, pause, view distance)')
    parser.add_argument('--fullscreen', action='store_true', help='start in full screen (F11 toggles)')
    parser.add_argument('--fps', type=int, choices=range(5, 21), metavar='5–20',
                        help='maximum display updates per second (default 12); detection still uses every scan')
    parser.add_argument('--speed', type=replay_speed, default=1.,
                        help='playback speed for --replay (e.g. 0.5, 1, 4)')
    parser.add_argument('--list-ports', action='store_true', help='list serial adapters and exit')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.list_ports:
        from s3000.ports import print_ports
        print_ports()
        return 0

    from s3000.gui import describe_range
    view_range, message = describe_range(args.view_range, english=True)
    if message:
        print(f'Note --range: {message}.', file=sys.stderr)

    port = args.port
    if port == 'auto':
        from s3000.ports import auto_port
        port, error = auto_port()
        if port is None:
            print(error, file=sys.stderr)
            return 2
        print(f'Adapter: {port}')

    error = check_source(port, args.replay, args.record)
    if error:
        print(error, file=sys.stderr)
        return 2

    from PyQt6.QtWidgets import QApplication
    from s3000.acquisition import Acquisition
    from s3000.gui import DEFAULT_FPS, ScanWindow

    mode = 'serial' if port else 'replay' if args.replay else 'demo'
    worker = Acquisition(mode=mode, port=port or '', baud=args.baud, replay=args.replay or '', speed=args.speed,
                         record=args.record or '')
    if args.record:
        print(f'Recording raw scans to {args.record}')
    app = QApplication(sys.argv[:1])
    window = ScanWindow(worker, controls=args.controls, view_range=view_range, fps=args.fps or DEFAULT_FPS)
    window.showFullScreen() if args.fullscreen else window.show()
    install_quit_handlers(app, window)
    return app.exec()


def install_quit_handlers(app, window):
    """Ctrl+C in the terminal and docker/systemd stop close the window cleanly.

    The first signal closes the window (worker thread is stopped, settings are
    saved); a second one exits immediately in case shutdown hangs.
    """
    from PyQt6.QtCore import QTimer

    def quit_handler(signum, _frame):
        if getattr(quit_handler, 'called', False):
            print('\nKilled.', file=sys.stderr)
            os._exit(128 + signum)
        quit_handler.called = True
        print('\nShutting down … (press Ctrl+C again to force)', file=sys.stderr)
        window.close()
        app.quit()

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, quit_handler)
    # Qt's event loop runs in C++; Python only sees signals when it gets
    # control, so wake it regularly independent of the GUI's own timers.
    wake = QTimer(app)
    wake.timeout.connect(lambda: None)
    wake.start(100)
    app._quit_wake_timer = wake


def run(argv=None):
    try:
        return main(argv)
    except KeyboardInterrupt:          # Ctrl+C before the window was open
        print('\nAborted.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(run())
