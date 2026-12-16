# Blender GPU Fluid Playground

**Ein experimenteller Wasserfall mit eigener GPU-Teilchenphysik in Blender.**

[Deutsch](#deutsch) · [English](#english) · [Quellen / References](THIRD_PARTY.md)

![Wasserfall-Vorschau / Waterfall preview](docs/images/waterfall.png)

## Deutsch

Ein Lern- und Experimentierprojekt für Flüssigkeitssimulation und Oberflächenrekonstruktion: Python steuert eigene C++-/HLSL-Kernels über DirectCompute. Blender stellt die Szene und die Bedienelemente bereit. Der GPU-Solver verwendet Position Based Fluids (PBF), adaptive Teilung/Vereinigung von Partikeln und experimentelle Rekonstruktion dünner Wasserfilme.

Kein Mantaflow, kein CUDA-Toolkit, keine externe Fluidbibliothek. Die Mesh-Übergabe an Blender läuft über die CPU; die Verarbeitung ist keine vollständig asynchrone GPU-Pipeline.

### Voraussetzungen

- Windows 64 Bit und eine Hardware-GPU mit Direct3D 11 / Compute Shader 5.0.
- Blender 4.5 LTS oder eine kompatible neuere Version; NumPy ist in Blender enthalten.
- Für den Quellcode-Build: Visual Studio Build Tools mit **Desktopentwicklung mit C++** und Windows SDK.
- Beim Ausführen der DLLs kann die Microsoft Visual C++ 2015–2022 x64 Runtime benötigt werden; sie wird nicht mitgeliefert.

Der neue Quellcode-Build und ein Szenenstart wurden mit Blender 4.5.1 und 5.2.0 auf einer NVIDIA RTX 3080 Ti geprüft. Das ist keine Zusage für andere GPUs oder konstante Bildraten. Linux/macOS werden vom DirectCompute-Backend nicht unterstützt.

### Start

1. Alle Quelldateien gemeinsam in einen Ordner entpacken.
2. `build.cmd` ausführen. Es baut die drei eigenen DLLs; es lädt nichts herunter.
3. `Start-Demo.cmd` ausführen. Eine neue Blender-Instanz startet mit Werkseinstellungen und erzeugt die Demo-Szene aus Quellcode.
4. Im 3D-Fenster `N` drücken und **GPU Wasser** öffnen. Dort befinden sich Pause, Neustart, Einzelschritt, Partikelansicht und Film-Regler.

Der Launcher sucht Blender 4.5, danach 5.2 und dann `blender` im PATH. Für einen anderen Installationsort vorher `BLENDER_EXE` auf den vollständigen Pfad setzen. Wenn du das separat vorbereitete Windows-Demopaket mit frisch gebauten DLLs verwendest, entfällt Schritt 2.

Manuell in einer neuen Blender-Instanz:

```powershell
blender --factory-startup --python wasserfall_fluid_sheets.py
```

Vorhandene `.blend`-Dateien, private Einstellungen und gespeicherte GPU-Zustände sind nicht enthalten. Die Vorschau oben stammt aus einem früheren Demonstrationszustand; der neue Start beginnt mit der Anfangsfüllung und sieht entsprechend anders aus.

### Grenzen offen benennen

- Die dünne Film-Darstellung verbessert die sichtbare Oberfläche; sie beweist keine physikalisch korrekte Filmstärke und ist nicht exakt volumengetreu.
- Die adaptive Split/Merge-Idee ist eine eigene PBF-Anpassung. Dies ist keine vollständige Implementierung des FLIP-Solvers von Ando et al.
- Kein validierter CFD-Solver, keine garantierte geschlossene Wasserfläche, keine festen Leistungsversprechen.
- Der aktuelle Solver ist auf die mitgelieferte Wasserfall-/Beckengeometrie zugeschnitten, kein allgemeines Kollisionssystem.

[Implementierungsnotizen auf Deutsch](docs/IMPLEMENTATION.de.txt) und [frühere Referenzmessungen](docs/reference-results/) enthalten Hintergründe und Einschränkungen. Alte Messungen sind **keine neuen Veröffentlichungsprüfungen**. Frühere Dateinamen und DLL-Varianten darin sind historisch; für diese Ausgabe gelten die Startschritte dieser README.

### Prüfen

Außerhalb von Blender benötigt der kurze GPU-Test Python mit NumPy:

```powershell
python -m pip install -r requirements-test.txt
python smoke_test.py
```

Er prüft endliche Werte, gültige Mesh-Indizes, Massenerhaltung und dass die Oberflächenrekonstruktion keine Positionen, Geschwindigkeiten oder Partikelmassen verändert. Die gesamte Laufzeit, Renderingqualität und wissenschaftliche Genauigkeit werden damit nicht abgedeckt.

`filmtest_pruefen.py` ist der längere experimentelle Vergleichstest für `filmtest_gpu.dll`. Er schreibt neue Messdateien in den aktuellen Projektordner; diese Dateien sind in Git ausgeschlossen. Er ist nicht Teil des kurzen Smoke-Tests.

## English

An experimental waterfall simulator combining custom C++/HLSL DirectCompute kernels with Python controls inside Blender. It explores Position Based Fluids, adaptive particle refinement and thin-film surface reconstruction. Mesh data is transferred back to Blender through the CPU.

### Build and run

Requires 64-bit Windows, a D3D11 hardware GPU and Blender 4.5 LTS or a compatible later version. Install Visual Studio C++ Build Tools and the Windows SDK, then run `build.cmd` followed by `Start-Demo.cmd`. No downloads occur in these scripts. A prepared Windows demo archive includes the freshly built DLLs so the build step can be skipped. The Visual C++ x64 Runtime may still be required.

The launcher opens a new Blender process with factory settings and generates the scene from source. It does not load an existing personal scene. Press `N` in the 3D view and select **GPU Wasser**. The controls are currently German. Set `BLENDER_EXE` for a custom Blender installation.

The source build and fresh-scene startup were checked in Blender 4.5.1 and 5.2.0 on an NVIDIA RTX 3080 Ti. The DirectCompute backend does not support Linux/macOS. Performance and behavior on other hardware are unverified.

This is not a validated CFD package. The thin-film geometry is a visualization approximation, not proof of correct film thickness or volume. Adaptive sampling is a custom PBF adaptation rather than the complete FLIP implementation from the cited research. The solver's collision setup is specific to the included scene.

The preview shows an earlier demonstration state; a fresh run starts from the initial fill. No previous `.blend` files, saved runtime snapshots, compiled third-party libraries or personal settings are included. Historical measurements are kept separately from the fresh publication checks.

Run `python smoke_test.py` after building, using Python with NumPy, for a short GPU consistency check. See [references and dependency notices](THIRD_PARTY.md). Own code and included demonstration images use the [MIT License](LICENSE).
