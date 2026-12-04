"""Geometry and MPI connectivity of three pyramids sharing a base, a side or an edge."""
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from mpi4py import MPI

from manapy.backends import types
from manapy.domain import Domain
from manapy.helpers import get_test_mesh
from operator_checks_3d import check_affine_operators


# Base areas 4, 4 and 3/2, with perpendicular heights 1, 2 and 1.
VOLUMES = np.array([4/3, 8/3, 1/2])
# Global vertex IDs -> incident pyramid IDs and area vector out of the first.
FACES = {
    (0, 1, 2, 3): ((0, 1), (0, 0, -4)),
    (0, 1, 4):    ((0, 2), (0, -1, 1)),
    (1, 2, 4):    ((0,), (1, 0, 1)),
    (2, 3, 4):    ((0,), (0, 1, 1)),
    (0, 3, 4):    ((0,), (-1, 0, 1)),
    (0, 3, 5):    ((1,), (-2, 0, -1)),
    (2, 3, 5):    ((1,), (0, 2, -1)),
    (1, 2, 5):    ((1,), (2, 0, -1)),
    (0, 1, 5):    ((1,), (0, -2, -1)),
    (0, 1, 6, 7): ((2,), (0, 0, -1.5)),
    (4, 6, 7):    ((2,), (0, -.5, 1)),
    (1, 4, 7):    ((2,), (.5, -.5, 1)),
    (0, 4, 6):    ((2,), (-.5, 0, .5)),
}


def check_faces(dom):
    owned = dom.cells.loctoglob
    global_nodes = dom.nodes.loctoglob if dom.size > 1 else np.arange(dom.nbnodes)
    remaining = {key: ref for key, ref in FACES.items() if any(gid in owned for gid in ref[0])}
    for fid, row in enumerate(dom.faces.nodeid):
        key = tuple(sorted(global_nodes[row[:row[-1]]]))
        adjacent, outward = remaining.pop(key)
        left, right = dom.faces.cellid[fid]
        owner = owned[left]
        if fid in dom.halofaces:
            halo = dom.faces.halofid[fid]
            assert 0 <= halo < dom.nbhalos
            incident = (owner, dom.halos.halosext[halo, 0])
        elif fid in dom.innerfaces:
            assert 0 <= right < dom.nbcells
            incident = (owner, owned[right])
        else:
            assert fid in dom.boundaryfaces
            incident = (owner,)
        assert tuple(sorted(incident)) == adjacent
        signed = np.array(outward) * (1 if owner == adjacent[0] else -1)
        np.testing.assert_allclose(dom.faces.normal[fid], signed, atol=1e-12)
        np.testing.assert_allclose(dom.faces.mesure[fid], np.linalg.norm(signed))
        assert signed @ (dom.faces.center[fid] - dom.cells.center[left]) > 0
    assert not remaining

    for cid, row in enumerate(dom.cells.faceid):
        fids = row[:row[-1]]
        assert len(set(fids)) == 5
        left, right = dom.faces.cellid[fids].T
        assert ((left == cid) | (right == cid)).all()
        signs = np.where(left == cid, 1, -1)
        np.testing.assert_allclose(dom.cells.nf[cid], signs[:, None] * dom.faces.normal[fids])


def verify(backend, ranks):
    comm = MPI.COMM_WORLD
    assert comm.size == ranks
    dim, path, _ = get_test_mesh("pyramids3d.msh")
    dom = Domain.create_domain(path, dim, backend=backend)
    owned = dom.cells.loctoglob
    np.testing.assert_array_equal(np.sort(np.concatenate(comm.allgather(owned))), [0, 1, 2])
    assert dom.nbcells > 0 and (dom.cells.type == types.MeshCell.PYRAMID).all()
    np.testing.assert_array_equal(dom.cells.faceid[:, -1], 5)
    np.testing.assert_allclose(dom.cells.volume, VOLUMES[owned])
    np.testing.assert_allclose(dom.cells.nf.sum(axis=1), 0., atol=1e-12)
    assert comm.allreduce(dom.nbghost) == 11
    check_faces(dom)

    # All pairs share vertices. Pyramids 1 and 2 share only the edge (0, 1).
    halo_ids = dom.halos.halosext[:, 0]
    np.testing.assert_array_equal(np.sort(halo_ids), np.setdiff1d([0, 1, 2], owned))
    if ranks > 1:
        received = dom.halo_comm.exchange(np.column_stack((owned, dom.cells.center, dom.cells.volume)))
        np.testing.assert_array_equal(received[:, 0], halo_ids)
        np.testing.assert_allclose(received[:, 1:], dom.halos.centvol)
        np.testing.assert_allclose(received[:, -1], VOLUMES[halo_ids])
        check_affine_operators(dom)


@pytest.mark.parametrize("backend", ["python", "numba", "cpp"])
@pytest.mark.parametrize("ranks", [pytest.param(1, id="serial"),
                                   pytest.param(2, id="mpi2", marks=pytest.mark.mpi),
                                   pytest.param(3, id="mpi3", marks=pytest.mark.mpi)])
def test_pyramids(tmp_path, monkeypatch, backend, ranks):
    if backend == "cpp" and find_spec(f"manapy_compute_{types.FLOAT_TYPE[5:]}_{types.INT_TYPE[3:]}") is None:
        pytest.skip("native backend unavailable")
    monkeypatch.chdir(tmp_path)
    if ranks == 1:
        verify(backend, ranks)
        return
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun unavailable")
    script = Path(__file__).resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(script.parents[2]), os.environ.get("PYTHONPATH", "")]),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    options = ["--oversubscribe"] if MPI.get_vendor()[0] == "Open MPI" else []
    subprocess.run(["mpirun", *options, "-n", str(ranks), sys.executable, "-m", "mpi4py",
                    str(script), backend, str(ranks)], env=env, check=True, timeout=180)


if __name__ == "__main__":
    verify(sys.argv[1], int(sys.argv[2]))
