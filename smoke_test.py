"""Small reproducible GPU check. Requires Windows, a built DLL, NumPy and D3D11 hardware."""
import json
from pathlib import Path
import numpy as np
from wasserfall_fluid_sheets import GPUModel


def main():
    model = GPUModel()
    try:
        mass_before = float(model.masses.sum(dtype=np.float64))
        model.sheets(True)
        model.sheetflow(True, .35)
        model.advance(24, cohesion=0.)
        position = model.positions.copy()
        velocity = model.velocities.copy()
        masses = model.masses.copy()
        assert np.isfinite(position).all() and np.isfinite(velocity).all()
        assert np.isfinite(masses).all() and (masses > 0).all()
        mass_after = float(masses.sum(dtype=np.float64))
        assert abs(mass_before - mass_after) < .05, 'Adaptive refinement must preserve total mass.'
        sizes = {}
        for label, thinfilm, thickness in [('standard', False, .012), ('thin-film', True, .012), ('automatic', True, 0.)]:
            vertices, faces = model.surface(thinfilm=thinfilm, thickness=thickness)
            assert len(vertices) > 0 and len(faces) > 0
            assert np.isfinite(vertices).all()
            assert faces.min() >= 0 and faces.max() < len(vertices)
            assert np.array_equal(model.positions, position), 'Surface reconstruction changed physical positions.'
            assert np.array_equal(model.velocities, velocity), 'Surface reconstruction changed velocity.'
            assert np.array_equal(model.masses, masses), 'Surface reconstruction changed mass.'
            sizes[label] = {'vertices': len(vertices), 'quads': len(faces)}
        result = {'passed': True, 'particles': model.count, 'mass_error': abs(mass_before-mass_after), 'surfaces': sizes}
        print(json.dumps(result, indent=2))
        return result
    finally:
        model.close()


if __name__ == '__main__':
    main()
