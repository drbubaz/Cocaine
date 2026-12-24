<div align="center">

<img src="launcher/src/assets/cocaine-logo.png" alt="Cocaine" width="440">

### GTA VI auf dem Laptop. In 2K, mit eigenem Launcher.

Abgestimmt auf NVIDIA-RTX-Laptops mit 8 GB VRAM.

![Version](https://img.shields.io/badge/Version-2.0.3-b794ff?style=for-the-badge&labelColor=1a1030)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-8b5cf6?style=for-the-badge&labelColor=1a1030)
![Lizenz](https://img.shields.io/badge/Lizenz-GPL--3.0-6d3df2?style=for-the-badge&labelColor=1a1030)

**[Herunterladen](../../releases)** · [Neu](#neu-in-203) · [Installation](#installation) · [Einstellungen](#einstellungen) · [Dateien](#dateien-und-ordner) · [Steuerung](#steuerung) · [Hilfe](#hilfe)

<br>

<img src="docs/images/launcher-spielen.jpg" alt="Startseite des Launchers mit Laptop-Profil und Schnelleinstellungen" width="880">

</div>

<br>

> [!IMPORTANT]
> Cocaine enthält **keine Spieldateien und keine Schlüssel** und umgeht keinen Kopierschutz. Du brauchst deine eigene, bereits lauffähige Spielkopie. Die Software ist noch in Erprobung.

## So funktioniert es

Cocaine besteht aus zwei Programmen, die zusammengehören:

| Programm | Aufgabe |
|---|---|
| **`cocaine-launcher.exe`** | Oberfläche für Einstellungen, Spielstände, Mods und Updates. Startet das Spiel |
| **`cocaine.exe`** | Kompatibilitätsschicht. Führt die Xbox-Series-Fassung deiner Spielkopie unter Windows mit Direct3D 12 aus |

Der Spielordner wird dabei nur gelesen. Alles, was Cocaine speichert, liegt in eigenen Ordnern.

## Neu in 2.0.3

- **Reiter Spieldateien:** Spielordner wählen oder automatisch suchen, Spielversion, freier Platz und Speicherverbrauch
- **Spielstände:** neuesten Stand aus einer früheren Installation mit Datum und Uhrzeit anzeigen und übernehmen
- **Sicherungen:** automatisch vor jedem Start, wenn sich etwas geändert hat, und mit einem Klick zurückholbar
- **Updates:** eigener Bereich mit installierter und neuer Version, auch für Vorabversionen
- **Oberfläche:** neue Reiterleiste, besser lesbare Schrift und klarere Knöpfe

Alle Versionen stehen in den [Änderungen](CHANGELOG.md).

## Funktionen

- **Laptop-Profile:** zwei fertige 2K-Einstellungen für 8 GB VRAM, mit einem Klick gesetzt
- **Moderne Grafik:** DLSS, Frame Generation, NVIDIA Reflex, HDR10 und Raytracing
- **Spielstände:** automatische Sicherung vor dem Start, Übernahme aus einer früheren Installation
- **Mods:** einzeln ein- und ausschalten, der Spielordner bleibt unverändert
- **Eingabe:** Xbox- und DualSense-Controller, Tastatur und Maus frei belegbar
- **PC-Einrichtung:** findet häufige Ursachen für Abstürze und behebt viele per Klick
- **Updates:** direkt im Launcher, per SHA-256 geprüft

<p align="center">
  <img src="docs/images/launcher-spieldateien.jpg" alt="Spieldateien mit Spielständen und Sicherungen" width="49%">
  <img src="docs/images/launcher-einstellungen.jpg" alt="Grafikeinstellungen" width="49%">
</p>

## Für welchen Computer

Entwickelt und eingestellt wird Cocaine für einen **ASUS ROG Strix G17 (G713PV)**. Andere Windows-PCs mit NVIDIA-RTX-Karte können funktionieren, sind aber nicht geprüft.

| | Referenz-Laptop | Empfohlen |
|---|---|---|
| **Grafikkarte** | GeForce RTX 4060 Laptop, 8 GB | GeForce RTX, 8 GB VRAM, aktueller Treiber |
| **Prozessor** | AMD Ryzen 9 7945HX | 8 Kerne, AVX2 erforderlich |
| **Arbeitsspeicher** | 32 GB DDR5-5600 | 32 GB |
| **Bild** | 2560 × 1440 | 2560 × 1440 |
| **System** | Windows 11 | Windows 10 oder 11, 64 Bit |
| **Laufwerk** | | NVMe-SSD |

## Installation

1. Lade `cocaine-win64.zip` unter [Releases](../../releases) herunter und entpacke es in einen eigenen Ordner, nicht in den Spielordner.
2. Starte `cocaine-launcher.exe`. Die Datei ist nicht signiert, Windows kann deshalb warnen.
3. Lade unter **Runtimes** die fehlenden Dateien von NVIDIA und Microsoft.
4. Wähle unter **Spieldateien** deinen Spielordner.
5. Klicke auf **Shader vorbereiten** und danach auf **Spielen**. Der erste Start dauert länger.

**Aktualisieren:** Klicke im Launcher auf **Nach Updates suchen**. Spielstände, Mods und Einstellungen bleiben erhalten. Version 2.0.2 und ältere musst du einmal von Hand ersetzen.

## Einstellungen

### Laptop-Profile

Auf RTX-Laptops mit 8 GB wird **Laptop 2K** beim ersten Start automatisch gesetzt. Deine vorherigen Werte werden dabei gesichert. Beide Profile wählst du auf der Startseite.

| Einstellung | Laptop 2K | Laptop 2K FPS |
|---|---|---|
| **Auflösung** | 2560 × 1440 | 2560 × 1440 |
| **DLSS** | Leistung | Ultra-Leistung |
| **Bildgrenze** | 30 FPS | 30 FPS |
| **Frame Generation** | aus | aus |
| **NVIDIA Reflex** | an | an |
| **Texturen** | 1 Stufe niedriger | 1 Stufe niedriger |
| **Volumetrische Effekte** | niedrig | niedrig |
| **Sichtweite für Details** | 50 % | 50 % |
| **Passanten und Verkehr** | 50 % | 40 % |
| **Bewegungsunschärfe** | aus | aus |
| **Gedacht für** | gleichmäßigen Lauf | wenn die FPS nicht reichen |

Die Werte sind Startpunkte, keine Messergebnisse.

### Was du wo einstellst

| Reiter | Inhalt |
|---|---|
| **Spielen** | Laptop-Profil, Konsolenprofil, Auflösung, Updates, Spielstart |
| **PC-Einrichtung** | Prüfung von Treiber, Grafikkarte, Auslagerungsdatei und Speicher, Umzug aus einer früheren Installation |
| **Spieldateien** | Spielordner, Spielstände, Sicherungen, Speicherplatz, Ordner |
| **Einstellungen** | Grafik, Upscaling und Frame Generation, Tastenbelegung, Aussehen, Erweitertes |
| **Runtimes** | Dateien von NVIDIA und Microsoft laden und prüfen |
| **Mods** | Mods hinzufügen, sortieren und ausschalten |
| **Konsole** | Protokoll und Support-Paket |

## Dateien und Ordner

### Im Programmordner

| Datei oder Ordner | Wofür |
|---|---|
| `cocaine-launcher.exe` | Damit startest du Cocaine |
| `cocaine.exe` | Führt das Spiel aus, wird vom Launcher gestartet |
| `shader-replace` | Angepasste Shader, gehören zum Programm |
| `D3D12`, `SDL3.dll` | Direct3D 12 und Controller, beide sind nötig |
| `dlss`, `streamline`, `mfg` | DLSS, Reflex und Frame Generation |
| `mods` | Deine Mods als `.dll` oder `.asi`, Unterordner sind erlaubt ([Anleitung](docs/mods.md)) |

`D3D12`, `SDL3.dll`, `dlss`, `streamline` und `mfg` liegen nicht im Download. Du lädst sie unter **Runtimes**.

### Deine Daten

| Datei oder Ordner | Inhalt | Löschen? |
|---|---|---|
| `data` | Spielstände, Sicherungen und `settings.ini` | **Nein**, sonst sind deine Spielstände weg |
| `cache` | Vorbereitete Shader | Ja, sie werden dann neu gebaut |
| `logs` | Protokolle für die Fehlersuche | Ja |
| `launcher-config.json` | Ordner und Startoptionen | Ja, dann stellst du sie neu ein |
| `bindings.ini` | Eigene Tastenbelegung | Ja, dann gilt der Standard |

Wo diese Ordner auf deinem PC liegen, zeigt der Reiter **Spieldateien**. Mit einer leeren Datei `cocaine-portable.txt` neben dem Launcher liegt alles im Programmordner. Lege sie vor dem ersten Start an.

### Spielstände

- **Übernehmen:** Der neueste Stand einer früheren Installation wird nur kopiert, das Original bleibt.
- **Sichern:** Vor jedem Start, wenn sich etwas geändert hat. Die letzten 5 automatischen Sicherungen bleiben.
- **Zurückholen:** Der aktuelle Stand wird vorher selbst gesichert.

## Steuerung

| Aktion | Controller | Tastatur |
|---|---|---|
| **Menü öffnen** | `View` + `Menu` | `F10` |
| **Zeile wählen** | Steuerkreuz hoch, runter | Pfeil hoch, runter |
| **Wert ändern** | Steuerkreuz links, rechts | Pfeil links, rechts |
| **Seite wechseln** | `LB`, `RB` | `Tab` |
| **Übernehmen** | `A` | `Enter` |
| **Zurück** | `B` | `Esc` |
| **Leistungsanzeige** | | `F9` |

Das Menü lässt sich auch mit der Maus bedienen.

## Hilfe

<details>
<summary><b>Das Spiel schließt sich beim Start</b></summary>

`D3D12` und `SDL3.dll` müssen neben `cocaine.exe` liegen. Prüfe das unter **Runtimes**.
</details>

<details>
<summary><b>Es ruckelt</b></summary>

Lass **Shader vorbereiten** ganz durchlaufen. Ist der VRAM in der F9-Anzeige voll, starte das Spiel neu und senke die Texturen.
</details>

<details>
<summary><b>Zu wenig FPS</b></summary>

Wähle **Laptop 2K FPS**, schließe das Netzteil an und schalte den Leistungsmodus ein.
</details>

<details>
<summary><b>Fehler ohne klare Ursache</b></summary>

Klicke unter **Konsole** auf **Support-Paket kopieren** und lege den Text deiner Fehlermeldung bei.
</details>

## Lizenz

Freie Software unter der [GNU GPL 3.0 oder neuer](LICENSE), ohne Gewährleistung. Cocaine ist eine veränderte Fassung bestehender Open-Source-Software. Ursprungsprojekte, Urheber und Drittlizenzen stehen in [ATTRIBUTION.md](ATTRIBUTION.md). Zum Selbstbauen dient `scripts/build-release.ps1`.

<sub>Kein offizielles Produkt. Keine Verbindung zu Rockstar Games, Take-Two Interactive, Microsoft oder NVIDIA. Alle Marken gehören ihren Inhabern.</sub>
