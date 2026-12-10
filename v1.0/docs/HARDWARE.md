# Hardwarebefund und Dokumentationsbasis

Stand: 5. November 2026.

## Beobachtet

In der ersten Sitzung: `/dev/ttyUSB0`, FTDI FT232R USB UART, VID:PID `0403:6001`, Adapter-Seriennummer `AL065B9H`, Treiber `ftdi_sio`. Stabiler Pfad: `/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_AL065B9H-if00-port0`. Das ist **keine Sensoridentifikation und kein RS422-Nachweis**.

Beim erneuten Prüfen nach dem Offline-Auftrag: kein USB-Seriell-Gerät sichtbar, kein `/dev/ttyUSB*`. `dmesg` meldet fehlende Berechtigung. Es wurden keine Rechte geändert und keine Scannerbefehle gesendet.

Die erste kurze passive Suche bei 9600/19200/38400/57600/115200 empfing keine Bytes. Das beweist keinen Defekt und schließt andere Baudraten oder Abfragebetrieb nicht aus.

## Herstellerquellen

- [SICK Telegram Listing Standard S3000/S300, 8015792/YY12, 2015-02-12](https://www.sick.com/media/docs/2/92/892/technical_information_s3000_standard_advanced_professional_remote_s300_standard_advanced_professional_de_en_im0022892.pdf): Kapitel 1.4 (Geltungsbereich), 2.3 (Schnittstelle), 4.4 (CRC), 5 (Abfragebetrieb), 6 (Dauerausgabe). Grundlage des Decoders; kein Nachweis der konkreten Firmware.
- [SICK Betriebsanleitung S3000, 8009942](https://www.sick.com/media/docs/3/63/863/operating_instructions_s3000_safety_laser_scanner_en_im0011863.pdf): elektrische Installation, insbesondere Anschlussbelegung auf gedruckter Seite 75. Die aktuell abgerufene Ausgabe ist neuer als das vermutete Gerät.

## Referenzbelegung — erst am exakten Gerät bestätigen

| Klemme laut neuerer SICK-Anleitung | Funktion |
|---|---|
| 25 | RxD− |
| 26 | RxD+ |
| 27 | TxD+ |
| 28 | TxD− |

Dies ist keine Zuordnung zu deinen offenen Drähten. Nach vollständiger Bestätigung gilt für passiven Empfang die Signalrichtung Scanner-TxD+ → Adapter-RxD+ und Scanner-TxD− → Adapter-RxD−. Scanner-Eingänge sind für den hier implementierten Empfang nicht erforderlich. Keine Aussagen zu Kabelfarben, A/B-Aliasnamen, Versorgungsklemmen oder Widerstandswerten ohne die passenden Unterlagen.

## Noch zu bestätigen

- Exaktes Typenschild, Sensor-/I/O-Modul, Systemstecker und Firmware.
- Adapter-Hersteller/Modell, RS422-Betriebsart und Anschlussbelegung.
- Versorgungsauslegung und tatsächliche Ader-zu-Klemme-Zuordnung.
- Baudrate, Dauerausgabe, vollständiger Messbereich und Winkelauflösung.
- Erster echter Rohdatensatz für den Vergleich mit der Simulation.

Aus empfangenen Telegrammen werden Protokollversion und Status sichtbar; damit ist die genaue Produktvariante nicht automatisch bekannt. Die Software verändert keine Sicherheitsfunktion und darf nicht als Sicherheitsauswertung verwendet werden.

Weitere Primärquelle zum Adapter: [FTDI USB-RS422-PCB Datenblatt](https://ftdichip.com/wp-content/uploads/2023/07/DS_USB_RS422_PCB.pdf). Dieses dokumentiert den zusätzlichen RS422-Transceiver; es identifiziert ausdrücklich nicht den vorhandenen Schraubklemmenadapter.

## Nachgereichte Fotos

- Typenschild: S30A-6011…; Endung nicht sicher lesbar, daher XA weiterhin unbestätigt. Fertigung Mai 2006, 24 V DC, Pmax 55 W. Schild verweist bei Identnummer auf Geräterückseite.
- Netzteil: Siemens LOGO!Power 6EP3333-6SB00-0AY0; Aufdruck OUTPUT DC 24 V / 4 A, grüne OK-LED. Das Foto ersetzt keine Spannungsmessung am Scanner.
- Adapter: fünf belegte Schraubklemmen; mittlerer IC scheint 26LS31M zu tragen. Dies ist ein Hinweis auf einen differentiellen Leitungstreiber, keine bestätigte Klemmenbelegung oder vollständige Adapteridentifikation.
- Scanneranzeige erscheint als 6; Dauerlicht/Blinken aus Standfoto nicht bestimmbar. Laut SICK-Diagnosetabelle bedeutet eine stehende 6 Warten auf/unvollständige Konfiguration, eine blinkende 6 Warten auf Neustart. Vor Maßnahmen durch Beobachtung bestätigen.
- Nächste benötigte Information: dauerhaft oder blinkend; Foto Adapterrückseite mit Klemmenbezeichnungen.

Diagnosequelle: SICK Betriebsanleitung 8009942, aktuelle Ausgabe ZE09, gedruckte Seite 138 (oben verlinkt). Für das Gerät von 2006 bleibt der Abgleich mit der passenden historischen Ausgabe erforderlich.
