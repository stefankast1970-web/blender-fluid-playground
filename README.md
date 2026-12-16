# Blender GPU Fluid Playground


> **Mit KI-Unterstützung entwickelt.** Dieses Projekt ist mit KI-Unterstützung entstanden, einschließlich der Arbeit am Quellcode und an der Dokumentation.
>
> **Developed with AI assistance.** This project was developed with AI assistance, including work on the source code and documentation.

> **Bisher nur auf meiner NVIDIA GeForce RTX 3080 Ti unter Windows getestet.** Ob der Simulator auf anderen Grafikkarten startet und brauchbar läuft, weiß ich bisher nicht.
>
> **Tested only on my NVIDIA GeForce RTX 3080 Ti under Windows.** I do not yet know whether it starts or runs usefully on other graphics cards.

**Ein experimenteller Wasserfall mit eigener GPU-Teilchenphysik in Blender.**

[Deutsch](#deutsch) · [English](#english) · [Quellen / References](THIRD_PARTY.md)

![Wasserfall-Vorschau / Waterfall preview](docs/images/waterfall.png)

## Deutsch

Ein Lern- und Experimentierprojekt für Flüssigkeitssimulation und Oberflächenrekonstruktion: Python steuert eigene C++-/HLSL-Kernels über DirectCompute. Blender stellt die Szene und die Bedienelemente bereit. Der GPU-Solver verwendet Position Based Fluids (PBF), adaptive Teilung/Vereinigung von Partikeln und experimentelle Rekonstruktion dünner Wasserfilme.

Kein Mantaflow, kein CUDA-Toolkit, keine externe Fluidbibliothek. Die Mesh-Übergabe an Blender läuft über die CPU; die Verarbeitung ist keine vollständig asynchrone GPU-Pipeline.

### Was ich tatsächlich getestet habe

| Bereich | Bisheriger Nachweis |
| --- | --- |
| Rechner / GPU | Ein Windows-Rechner mit meiner NVIDIA GeForce RTX 3080 Ti |
| Build | Die enthaltenen C++-Quellen wurden auf diesem Rechner neu gebaut. |
| Blender | Szenenstart im Hintergrund mit 4.5.1 LTS und 5.2.0 LTS |
| Kurzer GPU-Test | 24 Simulationsschritte; endliche Werte, gültige Mesh-Indizes und Massenerhaltung geprüft. Die Darstellung änderte dabei keine Partikelpositionen, Geschwindigkeiten oder Massen. |
| Andere Grafikkarten | Ungetestet – auch andere NVIDIA-Modelle sowie AMD, Intel und integrierte GPUs |
| Andere Treiber / längerer Betrieb | Nicht systematisch geprüft; der Treiberstand der bisherigen Tests wurde nicht dokumentiert. |

Das sind begrenzte Prüfungen auf meiner eigenen Hardware. Sie belegen weder allgemeine Kompatibilität noch einen stabilen Dauerbetrieb oder eine physikalisch korrekte Simulation. Frühere Vergleichsmessungen liegen separat unter `docs/reference-results/`; sie wurden für diese Veröffentlichung nicht vollständig wiederholt.

### Technische Voraussetzungen

Diese Angaben beschreiben das verwendete Backend und sind keine geprüfte Kompatibilitätsliste.

- Windows 64 Bit und eine Hardware-GPU mit Direct3D 11 / Compute Shader 5.0.
- Geprüfte Blender-Versionen: 4.5.1 LTS und 5.2.0 LTS. Andere Versionen sind ungetestet; NumPy wird aus Blender verwendet.
- Für den Quellcode-Build: Visual Studio Build Tools mit **Desktopentwicklung mit C++** und Windows SDK.
- Beim Ausführen der DLLs kann die Microsoft Visual C++ 2015–2022 x64 Runtime benötigt werden; sie wird nicht mitgeliefert.

Das Backend verwendet Windows-spezifisches DirectCompute. Linux/macOS werden damit nicht unterstützt. Aus der D3D11-Anforderung allein lässt sich nicht ableiten, dass eine bestimmte andere Grafikkarte mit diesem Prototyp funktioniert.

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
- Bei den Starts im Hintergrund meldete Blender beim Beenden rund 0,023 MB nicht freigegebenen Speicher. Die Ursache wurde bisher nicht untersucht.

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

### What I actually tested

| Area | Evidence so far |
| --- | --- |
| Machine / GPU | One Windows computer with my NVIDIA GeForce RTX 3080 Ti |
| Build | The included C++ sources were rebuilt on that machine. |
| Blender | Background scene startup in 4.5.1 LTS and 5.2.0 LTS |
| Short GPU check | 24 simulation steps; finite values, valid mesh indices and mass conservation checked. Surface reconstruction left particle positions, velocities and masses unchanged. |
| Other GPUs | Untested, including other NVIDIA models, AMD, Intel and integrated graphics |
| Other drivers / longer runs | Not systematically checked; the driver version used for the previous tests was not recorded. |

These are limited checks on my own hardware. They do not establish general compatibility, long-term stability or physical accuracy. Earlier comparison results are kept under `docs/reference-results/` and were not all rerun for this publication. Background Blender runs also reported about 0.023 MB of unfreed memory on exit; the cause has not been investigated.

### Build and run

The backend requires 64-bit Windows and a D3D11 hardware GPU. Those are technical requirements, not verified compatibility claims. Blender 4.5.1 LTS and 5.2.0 LTS were checked for scene startup; other versions are untested. Install Visual Studio C++ Build Tools and the Windows SDK, then run `build.cmd` followed by `Start-Demo.cmd`. No downloads occur in these scripts. A prepared Windows demo archive includes the freshly built DLLs so the build step can be skipped. The Visual C++ x64 Runtime may still be required.

The launcher opens a new Blender process with factory settings and generates the scene from source. It does not load an existing personal scene. Press `N` in the 3D view and select **GPU Wasser**. The controls are currently German. Set `BLENDER_EXE` for a custom Blender installation.

The DirectCompute backend is Windows-specific and does not support Linux/macOS. I have not tested any other graphics card and cannot yet say where else this prototype works.

This is not a validated CFD package. The thin-film geometry is a visualization approximation, not proof of correct film thickness or volume. Adaptive sampling is a custom PBF adaptation rather than the complete FLIP implementation from the cited research. The solver's collision setup is specific to the included scene.

The preview shows an earlier demonstration state; a fresh run starts from the initial fill. No previous `.blend` files, saved runtime snapshots, compiled third-party libraries or personal settings are included. Historical measurements are kept separately from the fresh publication checks.

Run `python smoke_test.py` after building, using Python with NumPy, for a short GPU consistency check. See [references and dependency notices](THIRD_PARTY.md). Own code and included demonstration images use the [MIT License](LICENSE).
