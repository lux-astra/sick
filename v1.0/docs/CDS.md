# SICK CDS unter Wine

CDS 3.7.2.225 SP7 aus dem vom Nutzer heruntergeladenen offiziellen Paket installiert.
SHA-256 des ZIP: `f0735fe4d326aae46a1088830d4264ad92ce066c5b0216bede815258c49c9854` (stimmt mit der SICK-Downloadseite überein).

Start: `../start-cds.sh` vom Projekt-Unterordner docs aus oder `./start-cds.sh` im Projektordner.

Eigene Wine-Umgebung: `vendor/cds/wine-prefix`. Installationsprotokoll: `vendor/cds/install.log`.

Die Windows-Software wird unter Wine betrieben; die Gerätekommunikation ist damit noch nicht bestätigt. Vor einer Konfigurationsübertragung müssen exakte Gerätevariante und Anschluss bestätigt und die vorhandene Konfiguration ausgelesen/gesichert sein. Dauerhafte Anzeige 6 ist noch keine vollständige Diagnose. Es wurde keine Scannerkonfiguration geschrieben.

Der FTDI-Adapter ist zusätzlich als **COM1** auf den stabilen `/dev/serial/by-id/`-Pfad abgebildet. Wine hat denselben Adapter automatisch auch als COM33 erkannt. Diese Zuordnung ersetzt keine Prüfung des physisch richtigen Anschlusses. CDS.exe und Main.exe wurden als laufende Prozesse bestätigt; eine visuelle Prüfung und Scannerverbindung stehen aus.

## Ziel für die Messdatenausgabe

Nach erfolgreicher Geräteerkennung und Sicherung des ausgelesenen Projekts:
- Datenquelle: direkt angeschlossener S3000 (Host/Standalone).
- Sendemodus: Continuous data output / kontinuierliche Ausgabe.
- Nutzdaten: ausschließlich Distanzmesswerte, vollständiger Messbereich; keine gemischten I/O-Blöcke.
- Baudrate: passende unterstützte Rate auf beiden Seiten; zunächst 38400 für die Verbindungsprüfung. Für volle Scanrate ist laut Telegrammdokumentation 500000 erforderlich, sofern Adapter und Verkabelung geeignet sind.
- Vorhandene Winkelauflösung übernehmen: Decoder unterstützt vollständige 381- oder 761-Punkt-Scans.

Diese Liste ist ein Zielprofil, keine bereits übertragene Gerätekonfiguration. Bei fehlender/inkompatibler Sicherheitskonfiguration (Anzeige 6) kann das Aktivieren der Messdatenausgabe allein unzureichend sein. Schutzfelder und Sicherheits-I/O lassen sich ohne bestätigte Gerätedaten und Anwendung nicht sinnvoll vorgeben.

## Wine-Reparatur

Die Registrierung aller CDS-Module ist abgeschlossen. Der erste Start zeigte Platzhaltertexte und einen `InvalidCastException`-Absturz des RK512-Kommunikationsdienstes unter Wine Mono. Das Startverzeichnis wurde korrigiert und Microsoft .NET 3.5 SP1 über Winetricks installiert (Installationscode 0). Die ursprüngliche Wine-Umgebung ist unter `vendor/cds/wine-prefix-before-dotnet` gesichert. Ein erneuter Programmstart und eine Bestätigung der Gerätekommunikation sind erforderlich; die Scannerkonfiguration wurde weiterhin nicht verändert.
