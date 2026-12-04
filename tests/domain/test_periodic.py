#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Periodic boundary-condition tests (2D + 3D, hex + tet, serial + MPI).

Exercises the full periodic chain that was restored on this branch:
  * domain construction on a periodic mesh (same-rank pairing + cross-rank halos);
  * the cell->node interpolation path used for VTK, including edge/corner nodes
    (the 3D "one-sided stencil" division-by-zero fix);
  * mass conservation of a linearly-advected field (nothing leaks at the seam);
  * cross-rank agreement on mass, time steps and every cell value in 2D and 3D.

Meshes are generated on the fly with gmsh (via manapy.api.meshgen); the whole
module skips if gmsh is not available. The 3D recipes matter:
  * HEX  : transfinite + Recombine  -> structured hexes, conforming.
  * TET  : transfinite LINES + Periodic Surface + FREE volume. A fully transfinite
           tet cube is rejected by the mesh reader (its volume tet-split does not
           match the boundary triangulation), so the volume is left unstructured
           but constrained to the (periodic-copied) surfaces.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from manapy.domain import Domain, Partitioning
from manapy.core.Variable import Variable

# --------------------------------------------------------------------- geo
_SQUARE = """
Point(1)={0,0,0,1};Point(2)={1,0,0,1};Point(3)={1,1,0,1};Point(4)={0,1,0,1};
Line(1)={1,2};Line(2)={2,3};Line(3)={3,4};Line(4)={4,1};
Line Loop(1)={1,2,3,4};Plane Surface(1)={1};
Transfinite Line{4,2}=NN;Transfinite Line{1,3}=NN;Transfinite Surface{1};
Physical Curve("in",11)={4};Physical Curve("out",22)={2};
Physical Curve("upper",33)={3};Physical Curve("bottom",44)={1};
Physical Surface("domain",1)={1};
Periodic Line{2}={-4} Translate{1,0,0};
Periodic Line{3}={-1} Translate{0,1,0};
"""

_CUBE_COMMON = """
Point(1)={0,0,0,1};Point(2)={1,0,0,1};Point(3)={1,1,0,1};Point(4)={0,1,0,1};
Point(5)={0,0,1,1};Point(6)={1,0,1,1};Point(7)={1,1,1,1};Point(8)={0,1,1,1};
Line(1)={1,2};Line(2)={2,3};Line(3)={3,4};Line(4)={4,1};
Line(5)={5,6};Line(6)={6,7};Line(7)={7,8};Line(8)={8,5};
Line(9)={1,5};Line(10)={2,6};Line(11)={3,7};Line(12)={4,8};
Line Loop(1)={1,2,3,4};Plane Surface(1)={1};
Line Loop(2)={5,6,7,8};Plane Surface(2)={2};
Line Loop(3)={1,10,-5,-9};Plane Surface(3)={3};
Line Loop(4)={3,12,-7,-11};Plane Surface(4)={4};
Line Loop(5)={4,9,-8,-12};Plane Surface(5)={5};
Line Loop(6)={2,11,-6,-10};Plane Surface(6)={6};
Surface Loop(1)={1,2,3,4,5,6};Volume(1)={1};
Transfinite Line "*" = NN;
"""
_CUBE_TAGS = """
Physical Surface("in",11)={5};Physical Surface("out",22)={6};
Physical Surface("upper",33)={4};Physical Surface("bottom",44)={3};
Physical Surface("front",55)={1};Physical Surface("back",66)={2};
Physical Volume("domain",1)={1};
Periodic Surface{6}={5} Translate{1,0,0};
Periodic Surface{4}={3} Translate{0,1,0};
Periodic Surface{2}={1} Translate{0,0,1};
"""
_CUBE_HEX = (_CUBE_COMMON + 'Transfinite Surface "*";\nTransfinite Volume "*";\n'
             'Recombine Surface "*";\nRecombine Volume "*";\n' + _CUBE_TAGS)
_CUBE_TET = _CUBE_COMMON + _CUBE_TAGS  # transfinite lines + periodic surfaces + free volume

# 2D UNSTRUCTURED periodic square: no transfinite surface, only a characteristic
# length -- the interior is unstructured triangles, but `Periodic Line` copies the
# master boundary edge mesh to its slave, so opposite boundaries stay conforming
# (which is all the coordinate-based periodic matching needs).
_SQUARE_UNS = """
Point(1)={0,0,0,LC};Point(2)={1,0,0,LC};Point(3)={1,1,0,LC};Point(4)={0,1,0,LC};
Line(1)={1,2};Line(2)={2,3};Line(3)={3,4};Line(4)={4,1};
Line Loop(1)={1,2,3,4};Plane Surface(1)={1};
Physical Curve("in",11)={4};Physical Curve("out",22)={2};
Physical Curve("upper",33)={3};Physical Curve("bottom",44)={1};
Physical Surface("domain",1)={1};
Periodic Line{2}={-4} Translate{1,0,0};
Periodic Line{3}={-1} Translate{0,1,0};
"""

# case id -> (geo, resolution n, dim)
_GEOS = {
    "2d":     (_SQUARE,     32, 2),
    "2d-uns": (_SQUARE_UNS, 24, 2),
    "3d-hex": (_CUBE_HEX,    6, 3),
    "3d-tet": (_CUBE_TET,    6, 3),
}
CASES = list(_GEOS)


def _gen(geo, n, dim, path):
    from manapy.api import meshgen
    geo = geo.replace("NN", str(n + 1)).replace("LC", repr(1.0 / n))
    return meshgen._run_gmsh(geo, dim, path)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    if shutil.which("gmsh") is None:
        pytest.skip("gmsh unavailable")
    d = tmp_path_factory.mktemp("periodic")
    out = {}
    for cid, (geo, n, dim) in _GEOS.items():
        path = _gen(geo, n, dim, str(d / (cid + ".msh")))
        out[cid] = (path, dim)
    return out


def _field(c):
    """A smooth field periodic in every direction of the unit box."""
    f = 1.0 + 0.1 * np.cos(2 * np.pi * c[:, 0]) + 0.05 * np.cos(2 * np.pi * c[:, 1])
    if c.shape[1] > 2:
        f = f + 0.03 * np.cos(2 * np.pi * c[:, 2])
    return f


# --------------------------------------------------------------- serial tests
@pytest.mark.parametrize("case", CASES)
def test_periodic_build(meshes, case):
    path, dim = meshes[case]
    dom = Domain.create_domain(path, dim, Partitioning.Par_Nodal, recreate=True)
    assert dom.nbcells > 0
    assert len(dom.periodicboundaryfaces) > 0        # periodicity was detected + wired


@pytest.mark.parametrize("case", CASES)
def test_periodic_node_interpolation(meshes, case):
    """cell->node interpolation of a smooth periodic field must stay bounded and
    accurate -- this exercises node_periodicid including edge/corner nodes, which
    used to blow up (division by zero) in 3D."""
    path, dim = meshes[case]
    dom = Domain.create_domain(path, dim, Partitioning.Par_Nodal, recreate=True)
    nb = dom.nbcells
    h = Variable(domain=dom)
    h.cell[:nb] = _field(np.asarray(dom.cells.center)[:nb])
    h.update_halo_value()
    h.update_ghost_value()
    h.interpolate_celltonode()
    hn = np.asarray(h.node)
    assert np.isfinite(hn).all()
    assert np.abs(hn).max() < 2.0                    # bounded (no blow-up)
    exact = _field(np.asarray(dom.nodes.vertex)[:len(hn)])
    assert np.abs(hn - exact).max() < 0.06           # accurate on these coarse meshes


@pytest.mark.parametrize("case", CASES)
def test_periodic_advection_conserves_mass(meshes, case):
    """Linear advection on a fully periodic domain conserves total mass to ~machine
    precision (nothing leaves the domain across the periodic seams)."""
    from manapy.solvers.advec.system import AdvectionSolver
    path, dim = meshes[case]
    dom = Domain.create_domain(path, dim, Partitioning.Par_Nodal, recreate=True)
    nb = dom.nbcells
    ne = Variable(domain=dom)
    vel = [Variable(domain=dom) for _ in range(dim)]
    S = AdvectionSolver(ne, vel=tuple(vel), order=1, cfl=0.8)
    ne.cell[:nb] = _field(np.asarray(dom.cells.center)[:nb])
    vol = np.asarray(dom.cells.volume)[:nb]
    m0 = float(np.sum(ne.cell[:nb] * vol))

    t = 0.0
    while t < 0.2:
        for w in vel:
            w.face[:] = 1.0
            w.interpolate_facetocell()
        dt = S.stepper()
        t += dt
        S.compute_fluxes()
        S.compute_new_val()

    m1 = float(np.sum(ne.cell[:nb] * vol))
    assert np.isfinite(ne.cell[:nb]).all()
    assert abs(m1 - m0) / m0 < 1e-12                 # mass conserved


def test_2d_upwind_translates_periodic_cell_averages(tmp_path, monkeypatch):
    """Check the translated profile at the same physical time on three grids."""
    from manapy.solvers.advec.system import AdvectionSolver

    if shutil.which("gmsh") is None:
        pytest.skip("gmsh unavailable")
    monkeypatch.chdir(tmp_path)
    errors = []
    final_time = 0.2
    for n in (8, 16, 32):
        path = _gen(_SQUARE + "\nRecombine Surface {1};", n, 2, str(tmp_path / f"square{n}.msh"))
        dom = Domain.create_domain(path, 2, backend="python")
        assert dom.nbcells == n * n and len(dom.periodicboundaryfaces) == 4 * n
        field = Variable(domain=dom)
        velocity = tuple(Variable(domain=dom) for _ in range(2))
        for component, speed in zip(velocity, (1., .25)):
            component.cell[:] = speed
            component.face[:] = speed
        solver = AdvectionSolver(field, velocity, order=1, cfl=.8)
        x, y = dom.cells.center[:, :2].T

        def exact(time):
            # Integral average of the Fourier modes over a square of side 1/n.
            return np.sinc(1 / n) * (np.cos(2*np.pi*(x - time)) + .5*np.sin(2*np.pi*(y - .25*time)))

        field.cell[:] = exact(0.)
        time = 0.
        while time < final_time:
            dt = solver.stepper()
            assert np.isfinite(dt) and dt > 0
            solver.dt = min(dt, final_time - time)
            solver.compute_fluxes()
            solver.compute_new_val()
            time += solver.dt
        reference = exact(final_time)
        volumes = dom.cells.volume
        errors.append(np.sqrt((volumes @ (field.cell - reference)**2) / (volumes @ reference**2)))
    orders = np.log2(np.asarray(errors[:-1]) / errors[1:])
    assert errors[-1] < .1 and np.all(orders > .8), (errors, orders)


# ------------------------------------------------------------------- MPI test
# Save the complete distributed field in global mesh order for comparison.
_MPI_DRIVER = r'''
import os, numpy as np
from mpi4py import MPI
from manapy.domain import Domain, Partitioning
from manapy.core.Variable import Variable
from manapy.solvers.advec.system import AdvectionSolver
C = MPI.COMM_WORLD
dim = int(os.environ["DIM"])
dom = Domain.create_domain(os.environ["MESH"], dim, Partitioning.Par_Nodal, recreate=True)
nb = dom.nbcells
ne = Variable(domain=dom); vel = [Variable(domain=dom) for _ in range(dim)]
S = AdvectionSolver(ne, vel=tuple(vel), order=1, cfl=0.8)
c = np.asarray(dom.cells.center)[:nb]
f = 1.0 + 0.1*np.cos(2*np.pi*c[:,0]) + 0.05*np.cos(2*np.pi*c[:,1])
if dim > 2: f = f + 0.03*np.cos(2*np.pi*c[:,2])
ne.cell[:nb] = f
vol = np.asarray(dom.cells.volume)[:nb]
def mass(): return C.allreduce(float(np.sum(ne.cell[:nb]*vol)), MPI.SUM)
m0 = mass(); t = 0.0; steps = []
while t < 0.2:
    for w in vel:
        w.face[:] = 1.0; w.interpolate_facetocell()
    dt = S.stepper()
    if not np.isfinite(dt) or dt <= 0: raise ValueError(f"invalid time step {dt}")
    steps.append(dt); t += dt; S.compute_fluxes(); S.compute_new_val()
m1 = mass()
change = C.allreduce(float(np.max(np.abs(ne.cell[:nb] - f))), MPI.MAX)
assert change > 1e-4, f"advection left the initial field unchanged (max change {change})"
parts = C.gather((dom.cells.loctoglob, ne.cell[:nb]), root=0)
if C.Get_rank() == 0:
    ids, field = (np.concatenate(rows) for rows in zip(*parts))
    order = np.argsort(ids)
    np.savez(os.environ["RESULT_FILE"], ids=ids[order], field=field[order], steps=steps, mass=[m0, m1])
'''


def _run_driver(script, mesh, dim, nprocs):
    from mpi4py import MPI
    result = script.parent / f"field-{nprocs}.npz"
    env = dict(os.environ, MESH=mesh, DIM=str(dim), RESULT_FILE=str(result))
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    mpi_options = ["--oversubscribe"] if MPI.get_vendor()[0] == "Open MPI" else []
    launcher = ["mpirun", *mpi_options, "-n", str(nprocs)] if nprocs > 1 else []
    subprocess.run(launcher + [sys.executable, str(script)], cwd=script.parent, env=env, check=True, timeout=900)
    with np.load(result, allow_pickle=False) as data:
        return dict(data)


@pytest.mark.mpi
@pytest.mark.parametrize("case", ["2d", "2d-uns", "3d-tet", "3d-hex"])
def test_periodic_cross_rank_matches_serial(meshes, tmp_path, case):
    """Track each global cell through advection on one, two and four ranks."""
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun not available")
    import meshio
    path, dim = meshes[case]
    count = sum(len(b.data) for b in meshio.read(path).cells if b.dim == dim)
    assert count > 0
    script = tmp_path / "driver.py"
    script.write_text(_MPI_DRIVER)
    serial = _run_driver(script, path, dim, 1)
    for n in (2, 4):
        parallel = _run_driver(script, path, dim, n)
        for run in (serial, parallel):
            np.testing.assert_array_equal(run["ids"], np.arange(count))
            assert run["field"].shape == (count,) and np.isfinite(run["field"]).all()
            np.testing.assert_allclose(run["mass"][1], run["mass"][0], rtol=1e-12)
        np.testing.assert_allclose(parallel["mass"], serial["mass"], rtol=1e-12)
        np.testing.assert_allclose(parallel["steps"], serial["steps"], rtol=1e-13, atol=0)
        np.testing.assert_allclose(parallel["field"], serial["field"], rtol=0, atol=1e-12)
