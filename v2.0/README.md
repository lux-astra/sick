# S3000 viewer

Shows the room and the people around a SICK S3000 safety laser scanner: live over RS422, from a raw recording, or as a simulation.

## Setup

Run once in this folder:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Launch modes

**Normal mode** shows only the view, without buttons (for example on a wall screen):

```bash
./start.sh                          # simulation
./start.sh --port auto              # live scanner
./start.sh --port auto --range 8    # live, fixed view distance of 8 m
```

**Control mode** adds a toolbar: *Reset* (forget room and people, learn again), *Einstellungen* (display settings), *Pause*, *Ansicht anpassen* (undo mouse zoom/pan), and a slider with a text field for the view distance. Mouse zoom and pan are enabled.

```bash
./start.sh --controls --port auto
```

`--range` sets the view distance in metres (0.5–49). Without it, with `max`, or with an invalid value the view uses the maximum distance and zooms to whatever the scanner sees. A fixed distance shows a half circle of that radius around the sensor (dashed ring) and hides everything beyond it. The text field in the settings (S, works in both modes) and in the control-mode toolbar accepts the same values (`8`, `3,5`, `12 m`, `max`). The settings dialog also shows the limits: 0.5 m minimum, 49 m maximum (the scanner's measuring range). The slider's right end means maximum.

Invalid values never crash the viewer. The field turns red, a short note says what was wrong (not a number, above 49 m, ≤ 0, below 0.5 m → set to 0.5 m), and the view falls back to the maximum. On the command line the same note is printed to stderr.

Other options: `--replay FILE.bin` plays a raw recording (`--speed 2` plays it twice as fast), `--baud` sets the scanner's baud rate (default 500000), `--fullscreen` starts in full screen. `./start.sh --help` lists everything.

The start checks its inputs first: a port that doesn't exist or isn't accessible (missing `uucp`/`dialout` group), a missing recording, or a `--speed` that isn't a number between 0 and 100 stops with a clear message and exit code 2.

### Keyboard (both modes)

| Key | Action |
|---|---|
| S | Settings: view distance and layers on/off (layers are saved between runs) |
| R | Reset: forget room and people and learn the background again |
| Space | Pause the view (reception and detection keep running) |
| + / − | Increase / decrease the view distance |
| 0 | Maximum view distance |
| F11 | Full screen |

Ctrl+C in the terminal closes the viewer cleanly.

## Finding the scanner's port

1. Plug in the USB–RS422 adapter and list the serial adapters:

   ```bash
   ./start.sh --list-ports
   ```

   ```
   /dev/serial/by-id/usb-FTDI_FT232R_USB_UART_AL065B9H-if00-port0
       /dev/ttyUSB0 · FT232R USB UART · 0403:6001 · SN AL065B9H
   ```

2. With exactly one adapter, `--port auto` picks it. With several, pass the `/dev/serial/by-id/...` path. It stays the same when you replug the adapter, unlike `/dev/ttyUSB0`.
3. Nothing listed? Check `lsusb` for the adapter and `sudo dmesg | tail` for kernel messages.
4. "Permission denied": your user needs the serial port group. That's `uucp` on Arch and `dialout` on Ubuntu (check with `stat -c %G /dev/ttyUSB0`). Add it with `sudo usermod -aG <group> "$USER"`, then log out and back in.
5. Connected but no scans: the baud rate must match the scanner's configuration, and the scanner must be set to continuous data output. The viewer only listens and never sends anything to the scanner.

## What you see

| | |
|---|---|
| Teal | Area the scanner has seen so far; dark = not visible from the sensor |
| Gray lines/points | The current scan |
| Yellow lines | Walls; round posts and table legs as circles, other fixed objects as outlines |
| Dashed yellow | Wall continuing behind something the scanner cannot see through |
| Green circle | Person, with ID and a trail of the last 6 seconds; dashed = briefly hidden, position predicted |

Keep the area clear for about half a second after start, while the viewer learns the empty room. It assumes the sensor stays fixed. After moving it, reset (R).

## How detection works

`s3000/background.py` learns the usual range of every laser ray. Returns clearly in front of that are foreground. `s3000/detection.py` groups them into leg and body shapes, pairs legs into people, and tracks each person with a Kalman filter. A track becomes a person once it has enough leg/body evidence and has actually moved, so chairs and boxes don't count. People who stop stay tracked. Someone walking behind another person keeps their ID. `s3000/room.py` turns the learned background into walls, corners, hidden wall parts and objects.

Every scan is processed (about 33 per second), independent of the screen refresh.

## Tests and benchmark

```bash
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/python tools/evaluate.py
```

`tools/evaluate.py` measures detection on simulated scenes with known ground truth: recall, false markers, ID switches, position error. `--other DIR` compares another detector package that uses the previous v2.0 API.
