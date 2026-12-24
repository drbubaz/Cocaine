<div align="center">

<img src="launcher/src/assets/cocaine-logo.png" alt="Cocaine" width="440">

### GTA VI auf dem Laptop. In 2K, mit eigenem Launcher.

Abgestimmt auf NVIDIA-RTX-Laptops mit 8 GB VRAM.

![Version](https://img.shields.io/badge/Version-2.0.3-b794ff?style=for-the-badge&labelColor=1a1030)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-8b5cf6?style=for-the-badge&labelColor=1a1030)
![Lizenz](https://img.shields.io/badge/Lizenz-GPL--3.0-6d3df2?style=for-the-badge&labelColor=1a1030)

**[Herunterladen](../../releases)** · [Installation](#installation) · [Steuerung](#steuerung) · [Hilfe](#hilfe)

<br>

<img src="docs/images/launcher-spielen.jpg" alt="Startseite des Launchers mit Laptop-Profil und Schnelleinstellungen" width="880">

</div>

<br>

> [!IMPORTANT]
> Cocaine enthält **keine Spieldateien und keine Schlüssel** und umgeht keinen Kopierschutz. Du brauchst deine eigene, bereits lauffähige Spielkopie. Die Software ist noch in Erprobung.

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

## Voraussetzungen

| | |
|---|---|
| **System** | Windows 10 oder 11, 64 Bit |
| **Grafikkarte** | NVIDIA GeForce RTX, 8 GB VRAM, aktueller Treiber |
| **Prozessor** | 8 Kerne empfohlen, AVX2 erforderlich |
| **Arbeitsspeicher** | 32 GB empfohlen |
| **Laufwerk** | NVMe-SSD empfohlen |

## Installation

1. Lade `cocaine-win64.zip` unter [Releases](../../releases) herunter und entpacke es in einen eigenen Ordner, nicht in den Spielordner.
2. Starte `cocaine-launcher.exe`. Die Datei ist nicht signiert, Windows kann deshalb warnen.
3. Lade unter **Runtimes** die fehlenden Dateien von NVIDIA und Microsoft.
4. Wähle unter **Spieldateien** deinen Spielordner.
5. Klicke auf **Shader vorbereiten** und danach auf **Spielen**. Der erste Start dauert länger.

**Aktualisieren:** Klicke im Launcher auf **Nach Updates suchen**. Spielstände, Mods und Einstellungen bleiben erhalten. Version 2.0.2 und ältere musst du einmal von Hand ersetzen.

## Laptop-Profile

| | Laptop 2K | Laptop 2K FPS |
|---|---|---|
| **Auflösung** | 2560 × 1440 | 2560 × 1440 |
| **DLSS** | Leistung | Ultra-Leistung |
| **Bildgrenze** | 30 FPS | 30 FPS |
| **Passanten und Verkehr** | 50 % | 40 % |
| **Gedacht für** | gleichmäßigen Lauf | wenn die FPS nicht reichen |

Die Werte sind Startpunkte, keine Messergebnisse.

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
