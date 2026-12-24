# Änderungen

## 2.0.1 (2026-12-24)

### Behoben
- Beim Übernehmen aus Cocaine 1 oder VODKA kommen jetzt auch die Mods mit, samt Unterordnern und zugehörigen Dateien. Vorhandene Mods werden nie überschrieben.
- Übernommene Spielstände ersetzen die hiesigen, statt sich mit ihnen zu vermischen. Bisher konnte ein neu begonnenes Spiel den alten Stand verdecken. Der ersetzte Stand bleibt als Sicherung und lässt sich im Launcher zurückholen.
- Angeboten wird das Profil mit dem zuletzt gespielten Stand, nicht mehr einfach der Ordner namens „Cocaine“.
- Ein unlesbarer Wert in der alten Konfiguration verhindert die Übernahme nicht mehr.
- Mods in Unterordnern von `mods` werden geladen und im Launcher angezeigt, wie in Cocaine 1.

## 2.0.0 (2026-12-24)

### Neu
- Eigener Launcher in Lavendel-Neon mit Frakturschrift, eigener Skyline und eigenem Symbol. F9 und F10 im selben Stil.
- Laptop-Profile „Laptop 2K“ und „Laptop 2K FPS“ für RTX-Laptops mit 8 GB. Das erste wird einmal automatisch gesetzt.
- Spielstände und Einstellungen aus einem früheren Cocaine lassen sich übernehmen.
- Rund 190 weitere deutsche Texte.

### Geändert
- Neue technische Basis, siehe [ATTRIBUTION.md](ATTRIBUTION.md). Shader werden einmal neu gebaut.
- Programme heißen `cocaine.exe` und `cocaine-launcher.exe`, mit eigenem Profil.
- Keine Updates aus fremden Repositories. Die Discord-Anzeige ist aus, bis du sie einschaltest.
