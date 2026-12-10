# S3000 viewer

Run these commands from this folder to install the viewer's dependencies:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./start.sh
```

The viewer starts acquiring scans as soon as it opens. Gray points and lines show the current scan, yellow lines mark learned walls and stationary objects, and green circles show tracked people. A white triangle marks the sensor at the origin. Teal shows the full area scanned so far. The dark background is unexplored. In simulation mode, a person enters after the tracker learns the background.

Each gray grid square is 1 m by 1 m. The view fits the scan automatically and adjusts when the visible area changes substantially.

Press **S** to open the display settings and toggle individual layers. Scan points along visible wall and object lines are hidden by default. Display settings are saved between runs.

Keep the scan area clear of people briefly while the viewer learns the background. The viewer assumes the sensor stays fixed. After moving it, press **Ctrl+R** in the viewer to clear the map and tracking and learn the background again.

To select a different source, launch with one of these options:

```bash
./start.sh --port /dev/serial/by-id/YOUR_ADAPTER --baud 500000
./start.sh --replay /path/to/scan.bin
```

Use the scanner's configured baud rate. Live mode reads continuous-output scans over the serial port.
