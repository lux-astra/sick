# SICK S3000 Viewer

- 2D-Laserscans per RS422, Simulation oder Wiedergabe einer `.bin`-Aufnahme
- Wand- und Objektlinien, Personenspuren, 1-m-Raster und Autozoom
- [v1.0](v1.0/README.md) enthält den ursprünglichen Viewer. [v2.0](v2.0/README.md) enthält die vereinfachte Ansicht.

## v2.0 starten

```bash
cd v2.0
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./start.sh
```

`./start.sh` startet die Simulation. Für Live-Daten den Adapter mit `ls /dev/serial/by-id/` finden und die Baudrate des Scanners verwenden.

```bash
./start.sh --port /dev/serial/by-id/DEIN_ADAPTER --baud 500000
./start.sh --replay /pfad/zur/aufnahme.bin
```

- **S** öffnet die Anzeigeeinstellungen.
- **Strg+R** löscht die Karte und lernt den Hintergrund neu.

Für **v1.0** die Python-Umgebung im Ordner `v1.0` einrichten und dort `./start-demo.sh` starten. Der Live-Start steht in der [v1.0-Anleitung](v1.0/README.md#schnellstart).
