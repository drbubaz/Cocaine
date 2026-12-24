# Änderungen

## 2.0.3 (2026-12-24)

### Neu
- Eigener Reiter **Spieldateien**: Spielordner wählen oder automatisch suchen, Spielversion und freier Platz, Spielstände, Speicherplatz, Ordner und Optionen.
- Der zuletzt gespeicherte Stand aus VODKA oder Cocaine 1 wird mit Datum und Uhrzeit angezeigt und lässt sich einzeln übernehmen. Er wird nur kopiert, der bisherige Stand vorher gesichert.
- Spielstände lassen sich im Launcher sichern und zurückholen. Vor jedem Start entsteht eine Sicherung, wenn sich etwas geändert hat; die letzten 5 automatischen bleiben. Abschaltbar.
- Der Shader-Cache lässt sich nach Rückfrage leeren.

### Geändert
- Ruhigeres, moderneres Fenster: neue Reiterleiste, besser lesbare Schrift und deutlichere Knöpfe.
- Updates haben einen eigenen Bereich. Er zeigt installierte und neue Version, was neu ist und warum eine Suche nicht geklappt hat.
- Die Ordner sind aus den Einstellungen in den Reiter Spieldateien umgezogen.

### Behoben
- Der Update-Knopf sucht dort, wo die Versionen erscheinen: `Bddha0/Cocaine`. Er findet jetzt auch Versionen, die auf GitHub als Pre-Release markiert sind.

## 2.0.2 (2026-12-24)

### Neu
- **View + Menu** am Controller öffnet und schließt das F10-Menü, wie in Cocaine 1. `LARP_OVERLAY_PAD_CHORD=0` schaltet das ab.
- Der Update-Knopf im Launcher holt neue Versionen von GitHub (`drbubaz/Cocaine`), prüft die SHA-256-Summe und startet neu. Runtimes, Mods, Spielstände und Einstellungen bleiben dabei unverändert.

### Behoben
- Links und rechts ändern im F10-Menü den gewählten Wert, statt die Seite zu wechseln. Seiten wechseln LB/RB, Tab und Bild auf/ab. Einstellungen, die das Bild neu aufbauen, gelten erst nach A oder Enter.
- Die Maus bedient das F10-Menü auch, wenn Maus und Tastatur fürs Spiel ausgeschaltet sind: mit Mauszeiger, Auswahl beim Darüberfahren und Mausrad.
- Ein schräg gehaltener Stick löst im Menü nur noch eine Richtung aus.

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
