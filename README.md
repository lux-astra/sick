# S3000 / Scan Studio

Lokales Python-Projekt für Arch Linux: **ohne Hardware sofort als Simulation nutzbar**. PyQtGraph zeigt eine bewegte 2D-Punktwolke. Simulation, Rohdaten-Wiedergabe und serieller Empfang verwenden denselben binären Decoder.

## Schnellstart

Alle Befehle im Projektordner ausführen. Einmalig die Python-Umgebung einrichten:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**1. Simulation (ohne Scanner):**

```bash
./start-demo.sh
```

Grüne Punkte zeigen einen synthetischen Raum mit bewegtem Hindernis; die Anzeige ist als Simulation markiert und öffnet keinen seriellen Port. Gegebenenfalls **Starten** klicken. Mausrad zoomt, Ziehen verschiebt die Ansicht.

> Hinweis: Ohne Argumente startet `python -m s3000` inzwischen im seriellen Modus und verlangt `--port`. Für die Simulation `--mode demo` bzw. `start-demo.sh` verwenden.

**2. Beispielaufnahme abspielen (echte Scans):**

```bash
.venv/bin/python -m s3000 --mode replay --replay captures/live-20261203-134749-vtL02b/scan.bin
```

**3. Live vom Scanner:**

1. Scanner mit 24 V versorgen, RS422-Adapter per USB anschließen.
2. Adapternamen ermitteln:
   ```bash
   ls /dev/serial/by-id/
   ```
3. Mit diesem Namen starten:
   ```bash
   ./start-live.sh --port /dev/serial/by-id/<NAME_AUS_SCHRITT_2>
   # mit Aufnahme nach captures/ (--capture muss zuerst stehen):
   ./start-live.sh --capture --port /dev/serial/by-id/<NAME_AUS_SCHRITT_2>
   ```
   Das Skript muss nicht angepasst werden; ein übergebenes `--port` ersetzt den eingetragenen Standardport. Standard sind 500000 Baud.

| Anzeige | Prüfung |
|---|---|
| 0 Bytes | Versorgung, Verkabelung, Adapter ist wirklich RS422 |
| Bytes, aber keine Scans | Baudrate falsch, z. B. `--baud 38400` oder die im Scanner konfigurierte Rate anhängen |

## Neuinstallation unter Arch Linux

```bash
sudo pacman -S --needed python python-pip usbutils
cd <PROJEKTORDNER>
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m s3000
```

Kein `sudo pip`. Die aktuelle Projektumgebung verwendet bereits vorhandene Systempakete mit; eine neu angelegte Umgebung installiert alle Abhängigkeiten aus `requirements.txt`.

## Bedienung

- Quelle wählen: Simulation, serieller Empfang oder Aufzeichnung.
- **Starten / Stoppen** öffnen und schließen die Erfassung. Bei laufendem Empfang sind Verbindungsparameter gesperrt.
- Mausrad zoomt; Ziehen verschiebt die Ansicht. Der gelbe Marker ist der Scannerursprung.
- **Ansicht pausieren** friert nur das Bild ein; Aufzeichnung und Empfang laufen weiter.
- **CSV exportieren** speichert den sichtbaren Scan samt Quelle, Statusbits, Winkel, Rohwert und Koordinaten.
- Optional vor dem Start einen neuen Dateinamen für Rohdaten eingeben. Existierende Dateien werden nicht überschrieben.
- Eine `.bin.json`-Begleitdatei dokumentiert Quelle, Uhrzeit und Einstellungen. Beide Dateien zusammen aufbewahren.
- Ausgegraute Punkte und ein Hinweis kennzeichnen ausbleibende aktuelle Daten. Ein Lockout wird angezeigt, aber nicht zurückgesetzt.

## Ohne Scanner testen

```bash
mkdir -p captures
.venv/bin/python -m s3000 --headless --seconds 3 --record captures/demo.bin
.venv/bin/python -m s3000 --mode replay --replay captures/demo.bin
.venv/bin/python -m unittest discover -s tests -v
```

Eine neue Aufnahme braucht einen neuen Dateinamen. Replay verwendet angenähertes Tempo, keine Original-Zeitstempel. Rohdaten enthalten unveränderte empfangene Bytes; Simulationsaufnahmen sind in der Begleitdatei als synthetisch gekennzeichnet.

## Vor Anschluss: Identität, Versorgung und Leitungen prüfen

1. Vollständiges Typenschild, Artikelnummer, Seriennummer, Sensor-/I/O-Modul und Systemstecker erfassen. `S30A-6011XA`, Baujahr 2006, bleibt bis zur Sichtprüfung eine Vermutung.
2. Passende Betriebsanleitung für diese Ausführung beschaffen. Die neuere Anleitung ist eine Referenz, keine pauschale Freigabe für ein Gerät von 2006.
3. Adaptermodell und Datenblatt prüfen: ausdrücklich **RS422-Empfänger** erforderlich. FTDI `0403:6001` bezeichnet nur den USB/UART-Chip. Daraus folgen weder RS422, RS232 noch TTL-Pegel. Ein reiner TTL- oder RS232-Adapter darf nicht direkt an RS422 angeschlossen werden. Ein nur zweidrahtiger RS485-Adapter ist nicht automatisch geeignet. A/B-Bezeichnungen nicht ohne Datenblatt in +/− übersetzen.
4. Im spannungsfreien Zustand jede benötigte Leitung bis zur dokumentierten Steckerklemme nachvollziehen und beschriften. **Keine Kabelfarben zuordnen oder erraten.** Bei fehlendem Zugang/Plan nicht experimentell mit Spannung suchen.
5. 24-V-Versorgung, Polarität, zulässige Toleranz, Sicherung, Einschaltbedarf, Bezugspotential und Schirmung anhand der konkreten Betriebsanleitung und des Netzteils prüfen. Die genannten 4–5 A sind **keine hier bestätigte Herstelleranforderung**. USB versorgt den Scanner nicht. Offene unbenutzte Adern einzeln isolieren.
6. Referenzbelegung siehe [Hardware und Quellen](docs/HARDWARE.md). Erst nach Übereinstimmung mit dem tatsächlichen Systemstecker verbinden. Für passiven Empfang genügt logisch die Senderichtung Scanner → Adapter; Masseführung, Schirm, Isolation und Abschlusswiderstände müssen den beiden Geräteunterlagen entsprechen.
7. OSSD, Wiederanlauf, EDM, Schutzfelder, EFI und andere Sicherheitsanschlüsse nicht brücken oder umkonfigurieren. Dieses Projekt stellt keine Maschinenfreigabe her. Elektrische Inbetriebnahme eines Sicherheitsgeräts durch entsprechend qualifizierte Personen prüfen lassen.

## Geräte und Berechtigungen finden

```bash
.venv/bin/python -m s3000 --diagnose
lsusb
ls -l /dev/serial/by-id/ /dev/ttyUSB*
sudo dmesg --ctime | tail -80
id
```

`--diagnose` öffnet keine Ports und ändert keine Rechte. Auf diesem Laptop ist `dmesg` ohne zusätzliche Rechte gesperrt. Prüfe den tatsächlichen Gruppenbesitzer des Ports. Falls er `uucp` ist und dein Benutzer diese Gruppe nicht besitzt:

```bash
sudo usermod -aG uucp "$USER"
```

Danach vollständig ab- und anmelden. Keine pauschalen `chmod 777`-Regeln. Nicht mehrere Programme gleichzeitig auf denselben Port zugreifen lassen; gegebenenfalls die frühere `sensor-console` schließen.

## Echte Daten empfangen

Erst nach abgeschlossener Hardwareprüfung. Den tatsächlichen stabilen Portnamen einsetzen:

```bash
.venv/bin/python -m s3000 --mode serial \
  --port /dev/serial/by-id/DEIN_ADAPTER --baud 38400
```

Die Baudrate muss zur vorhandenen Scannerkonfiguration passen. Unterstützte Auswahl: 9600, 19200, 38400, 125000, 250000, 500000; jeweils 8N1. Auch Adapter und Treiber müssen die gewählte Rate tatsächlich unterstützen.

**Voraussetzung ist bereits aktivierte Dauerausgabe vollständiger Scans.** Im Abfragebetrieb bleibt dieser passive Leser stumm. Das Projekt sendet weder Start-/Stoptelegramme noch Token-, Konfigurations-, Reset- oder Sicherheitsbefehle. Eine Änderung der Scannerkonfiguration wird hier bewusst nicht automatisiert. Falls die Dauerausgabe nicht aktiv ist, ist vor Livebetrieb eine fachkundige Prüfung der bestehenden Konfiguration erforderlich.

## Unterstützter Decoder und Grenzen

S3000 Standard-Telegramme der Dauerausgabe, Protokoll 0x0102/0x0103, direkter Host (Adresse 7), Distanzblock BBBB/1111, vollständige Scans mit 381 oder 761 Werten. Länge, CRC und Format werden geprüft; zerstückelte Daten werden zusammengesetzt. Distanzbits und Statusbits bleiben getrennt. Winkel beziehen sich auf das Scannerkoordinatensystem; eine Montageausrichtung muss später extern berücksichtigt werden.

Keine automatische Erkennung des exakten Sensormodells oder der Firmware aus diesen Scan-Telegrammen. Keine Unterstützung für S300, Expert-Sonderformate, Teilsektoren, gemischte Datenblöcke, Token-/Abfragebetrieb oder automatische Baudratensuche. Nicht unterstützte Daten werden gezählt; Rohaufzeichnung ist dennoch möglich. Ohne echte Aufzeichnung ist die Gerätekompatibilität noch nicht bestätigt.

## Diagnose

| Beobachtung | Prüfung |
|---|---|
| Kein Port | USB-Kabel, Adapter, `lsusb`, Kernelmeldungen |
| Zugriff verweigert | Portgruppe und neue Anmeldung prüfen |
| Port belegt | Zweites Terminal, alte Konsole oder anderen seriellen Leser schließen |
| 0 Bytes | Versorgung, richtiger physischer Anschluss, RS422-Empfänger, vorhandener Sendemodus |
| Bytes, keine Scans | Baudrate, Dauerausgabeformat, Teilsektoren; Rohdaten speichern |
| CRC-Fehler | Leitung, Paarzuordnung, Baudrate, Pegel, Abschluss/Schirm gemäß Datenblättern |
| Nicht unterstützte Telegramme | Protokoll-/Block-/Punktzahlhinweis beachten; keine Winkel erfinden |
| Lockout | Herstellerdiagnose verwenden; das Programm quittiert und umgeht nichts |
| USB getrennt | Fehler wird angezeigt; nach Wiederanschluss Port wählen und neu starten |
| Qt startet nicht | Grafische Sitzung prüfen; `--headless` funktioniert ohne Fenster |

Logs liegen in `logs/s3000.log`, begrenzt auf 2 MB je Datei mit drei Rotationen. Rohaufnahmen wachsen bis zum Stoppen; freien Speicher beachten. Fehler in der Aufnahme beenden die Erfassung sichtbar.

## Verifikation

Automatische Tests: unabhängige CRC-Prüfwerte, Bytefragmentierung, mehrere Telegramme, beschädigte CRC/Länge, unbekannte Versionen, Teilscans, Rauschdaten, Aufnahme/Replay und serielle Pseudoterminal-Verbindung inklusive Abziehen. Ein Pseudoterminal prüft Softwareverhalten, **keine RS422-Elektrik**.

[Dokumentation und offene Hardwarefragen](docs/HARDWARE.md)
