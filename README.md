<div align="center">

<img src="launcher/src/assets/cocaine-logo.png" alt="Cocaine" width="460">

**GTA VI auf dem PC spielen, abgestimmt auf RTX-Laptops mit 8 GB VRAM**

![Version](https://img.shields.io/badge/Version-2.0.3-b794ff?style=flat-square)
![Plattform](https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-5b3fa0?style=flat-square)
![Grafik](https://img.shields.io/badge/NVIDIA-RTX-5eead4?style=flat-square)
![Lizenz](https://img.shields.io/badge/Lizenz-GPL--3.0-33235c?style=flat-square)

[Installation](#installation) · [Laptop-Profile](#laptop-profile) · [Hilfe](#hilfe-bei-problemen) · [Selbst bauen](#selbst-bauen) · [Lizenz](#lizenz-und-herkunft)

<img src="docs/images/launcher-spielen.jpg" alt="Startseite des Cocaine-Launchers mit Laptop-Profil und Schnelleinstellungen" width="860">

</div>

## Überblick

Cocaine besteht aus einem Launcher und einer Kompatibilitätsschicht. Sie führt die Xbox-Series-Fassung des Spiels unter Windows mit Direct3D 12 aus. Entwickelt und eingestellt wird für den **ASUS ROG Strix G713PV** (Ryzen 9 7945HX, RTX 4060 Laptop, 32 GB RAM) in **2560 × 1440**.

> [!IMPORTANT]
> Cocaine enthält **keine Spieldateien und keine Schlüssel**. Du brauchst deine eigene, bereits lauffähige Spielkopie. Ein Kopierschutz wird nicht umgangen.

## Funktionen

| Bereich | Was drin ist |
|---|---|
| **Laptop-Profile** | Zwei fertige Einstellungen für 2K auf 8-GB-Karten, mit einem Klick gesetzt |
| **Bild** | DLSS, Frame Generation, NVIDIA Reflex, HDR10, Raytracing-Optionen |
| **Im Spiel** | F9 zeigt FPS, Frametime und VRAM. F10 öffnet das Menü |
| **PC-Einrichtung** | Prüft Treiber, Auslagerungsdatei und GPU-Auswahl und behebt Häufiges per Klick |
| **Spieldateien** | Spielordner, Sicherungen der Spielstände und Speicherplatz in einem eigenen Reiter |
| **Umzug** | Kopiert Spielstände und Einstellungen aus einem früheren Cocaine, das Original bleibt unverändert |
| **Mods** | Einzeln ein- und ausschalten, ohne den Spielordner zu verändern |
| **Eingabe** | Tastatur und Maus frei belegbar, Xbox- und DualSense-Controller |
| **Sprachen** | Deutsch, Englisch und weitere |

<p align="center">
  <img src="docs/images/launcher-spieldateien.jpg" alt="Reiter Spieldateien mit Spielständen und Sicherungen" width="49%">
  <img src="docs/images/launcher-einstellungen.jpg" alt="Einstellungen" width="49%">
  <img src="docs/images/launcher-runtimes.jpg" alt="Geprüfte Laufzeitdateien" width="49%">
</p>

## Voraussetzungen

| | Empfohlen |
|---|---|
| **System** | Windows 11, 64 Bit, aktuelle Updates |
| **Grafikkarte** | NVIDIA GeForce RTX mit 8 GB VRAM und aktuellem Treiber |
| **Prozessor** | 8 Kerne, AVX2 ist Pflicht |
| **Arbeitsspeicher** | 32 GB |
| **Speicher** | NVMe-SSD mit freiem Platz für Shader |
| **Außerdem** | Microsoft Edge WebView2, bei Windows 11 schon dabei |

## Installation

> [!NOTE]
> Cocaine ist noch in Erprobung. Das Paket `cocaine-win64.zip` liegt unter [Releases](https://github.com/Bddha0/Cocaine/releases). NVIDIA- und Microsoft-Dateien sind aus Lizenzgründen nicht enthalten, der Launcher lädt sie unter **Runtimes** von den Herstellern.

1. Entpacke den Ordner `Cocaine-2` an einen eigenen Ort, zum Beispiel auf den Desktop. Nicht in den Spielordner und nicht in ein älteres Cocaine.
2. Starte `cocaine-launcher.exe`. Die Datei ist nicht signiert, Windows SmartScreen kann deshalb warnen.
3. Wähle unter **Spieldateien** deinen Spielordner oder lass ihn automatisch suchen.
4. Optional: Übernimm unter **Spieldateien → Spielstände** deinen neuesten Stand aus VODKA oder Cocaine 1. Mods und Einstellungen kommen unter **PC-Einrichtung** mit.
5. Setze auf **Spielen** das Profil **Laptop 2K**.
6. Klicke auf **Shader vorbereiten** und danach auf **Spielen**. Der erste Start dauert länger.

### Aktualisieren

Klicke im Launcher oben rechts auf die Versionsnummer. Die Startseite zeigt den Stand ebenfalls an. Liegt unter [Releases](https://github.com/Bddha0/Cocaine/releases) eine neuere Version, erscheint **Aktualisieren und neu starten**. Der Launcher prüft das Paket per SHA-256. Spielstände, Mods, Einstellungen und Runtimes bleiben erhalten.

Bis Version 2.0.2 musst du einmal von Hand aktualisieren.

## Laptop-Profile

| | Laptop 2K | Laptop 2K FPS |
|---|---|---|
| **Ausgabe** | 2560 × 1440 | 2560 × 1440 |
| **DLSS** | Leistung | Ultra-Leistung |
| **Bildgrenze** | 30 FPS | 30 FPS |
| **Frame Generation** | aus | aus |
| **Passanten und Verkehr** | 50 % | 40 % |
| **Gedacht für** | gleichmäßigen Lauf | wenn es unter 25 FPS bleibt |

Auf einer RTX-Laptop-Karte mit 8 GB wird **Laptop 2K** beim ersten Start automatisch gesetzt. Deine vorherigen Einstellungen werden dabei gesichert. Die Werte sind Startpunkte, noch keine Messergebnisse.

## Tasten im Spiel

| Taste | Funktion |
|---|---|
| `F9` | Leistungsanzeige |
| `F10` oder `View` + `Menu` am Controller | Menü öffnen und schließen |
| `F11` | Hinweis schließen |
| `Alt` + `Enter` | Fenster oder randlos |

**Im F10-Menü**

| | Controller | Tastatur | Maus |
|---|---|---|---|
| Zeile wählen | Steuerkreuz oder linker Stick | Pfeil hoch, runter | darüberfahren oder Mausrad |
| Wert ändern | links, rechts | Pfeil links, rechts | Klick, Rechtsklick zurück |
| Seite wechseln | `LB`, `RB` | `Tab`, `Bild auf`, `Bild ab` | Klick auf den Reiter |
| Bearbeiten, übernehmen | `A` | `Enter` | |
| Zurück, schließen | `B` | `Esc` | |

`View` ist die Taste mit den zwei Fenstern, `Menu` die mit den drei Strichen.

## Hilfe bei Problemen

| Problem | Lösung |
|---|---|
| **Spiel schließt sich beim Start** | `D3D12` und `SDL3.dll` müssen neben `cocaine.exe` liegen. Danach unter **Runtimes** auf **Erneut prüfen** klicken |
| **Ruckler nach dem ersten Start** | **Shader vorbereiten** ganz durchlaufen lassen |
| **FPS fallen nach längerem Spielen** | VRAM in F9 prüfen. Ist er voll, das Spiel neu starten und die Texturen senken |
| **Zu wenig FPS** | **Laptop 2K FPS** wählen, Netzteil anschließen, Leistungsmodus einschalten |
| **Fehler ohne klare Ursache** | Unter **Konsole** auf **Support-Paket kopieren** klicken und den Text der Fehlermeldung beilegen |

## Selbst bauen

Benötigt werden Rust, Node.js 24, Visual Studio Build Tools mit C++ und der DirectX Shader Compiler.

```powershell
.\scripts\build-release.ps1
```

| Ordner | Inhalt |
|---|---|
| `apps/larp` | Hauptprogramm `cocaine.exe` |
| `crates` | Grafik, Shader-Übersetzung, Eingabe, Ton, Mods |
| `launcher` | Launcher (Tauri, TypeScript) |
| `shaders` | Eigene Ersatz-Shader |
| `docs` | Anleitungen für Mods und Entwicklung |

## Lizenz und Herkunft

Launcher-Gestaltung, Laptop-Abstimmung und Änderungen: © 2026 **drbubaz**.

Cocaine ist freie Software unter der [GNU GPL 3.0 oder neuer](LICENSE), ohne Gewährleistung. Es ist eine veränderte Fassung bestehender Open-Source-Software. Alle Ursprungsprojekte, Urheber und Drittlizenzen stehen in [ATTRIBUTION.md](ATTRIBUTION.md). Wer Cocaine weitergibt, muss den Quellcode unter derselben Lizenz mitliefern.

Kein offizielles Produkt. Keine Verbindung zu Rockstar Games, Take-Two Interactive, Microsoft oder NVIDIA. Alle Marken gehören ihren Inhabern.
