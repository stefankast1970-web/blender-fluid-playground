# Scientific references and third-party components

The project is an experimental implementation informed by the following publicly described methods:

- Macklin / Müller: **Position Based Fluids**. https://mmacklin.com/pbf_sig_preprint.pdf
- Ando / Thürey / Tsuruno (2012): **Preserving Fluid Sheets with Adaptively Sampled Anisotropic Particles**. https://ryichando.graphics/sheetflip/tvcg.html
- Yu / Turk: **Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic Kernels**. https://faculty.cc.gatech.edu/~turk/my_papers/sph_surfaces.pdf

These are references to research, not a claim that the project reproduces every method or validation result. The papers are not bundled. In particular, the adaptive PBF variant is not the complete sheet-preserving FLIP solver.

The repository's MIT license covers the project's own source and demonstration images. Blender, Python, NumPy, Microsoft SDK headers/libraries and the Visual C++ runtime keep their own licenses. They are installed separately and are not bundled. The Windows demo archive contains only DLLs built from this project's included source, not third-party runtime DLLs.

The Blender integration uses bpy and is intended to be used with Blender; no Blender binary is redistributed. Scientific author names here are public attribution. No private identity, saved Blender scene, user configuration or simulation snapshot is included.
