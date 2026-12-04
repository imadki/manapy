# manapy

`manapy` is a Python framework for solving systems of conservation laws with the
**cell-centered finite-volume method** on unstructured, possibly hybrid, meshes
in 2D and 3D. The same solver code runs serially, across many **MPI** ranks, and
on **CUDA GPUs**, and a small high-level API lets you set up a simulation in a
few lines.

## Features

- Finite-volume operators on unstructured / hybrid / periodic 2D and 3D meshes.
- Runtime selection of Python, Numba, C++, Numba CUDA, or C++ CUDA kernels.
- Distributed **MPI** domain decomposition with halo exchange.
- Distributed linear solvers via **PETSc**, **MUMPS**, **Ginkgo**, or **SciPy**.
- Built-in solvers: advection, advection–diffusion, Burgers, diffusion / Poisson
  / Darcy, compressible Euler, shallow water, and shallow-water MHD.
- Standard mesh I/O through [`meshio`](https://github.com/nschloe/meshio) and VTK
  output for ParaView.

## Requirements

- Python 3.8+
- A working MPI runtime for `mpi4py`
- (optional) a CUDA toolchain for the GPU backend; PETSc / MUMPS for the
  corresponding linear solvers

## Install

```bash
python3 -m pip install .            # standard install
python3 -m pip install -e ".[dev]"  # editable install + test dependencies
```

Build a wheel locally:

```bash
python3 -m build
pip install dist/*.whl
```

See the [c_api readme](./manapy/c_api/README.md) (Section 7 — uploading to PyPI;
Section 4 — manylinux wheel build), and the backend setup guides:
[MUMPS](./tools/install_mumps4py.md), [PETSc](./tools/install_petsc4py.md).

## Quickstart

Advect a Gaussian blob on a 128×128 mesh and write VTK output:

```python
import numpy as np
from manapy.api import Mesh, AdvectionModel

mesh = Mesh.rectangle(bounds=((0, 1), (0, 1)), n=(128, 128), cell_type="quad")
phi = mesh.field("phi",
                 init=lambda x, y, z: np.exp(-((x - 0.25)**2 + (y - 0.5)**2) / 0.01),
                 limiter="vanalbada")
model = AdvectionModel(phi, mesh, velocity=(2.0, 0.0), cfl=0.8, order=2, scheme="upwind")
model.run(T=0.25, output_every=10)
```

Run it in parallel with `mpirun -n 4 python quickstart.py` — no code change
needed.

## Compute backends

Pass `backend=` to `Mesh`, `Mesh.rectangle`, or `Domain.create_domain`. For example,
`Mesh("square.msh", backend="cpp-cuda")` selects the compiled CUDA kernels.

| `backend` | Device | Kernel compilation |
| --- | --- | --- |
| `python` | CPU | Interpreted |
| `numba` (default) | CPU | Numba JIT |
| `numba-cuda` | NVIDIA GPU | Numba CUDA JIT |
| `cpp` | CPU | C++ at build time |
| `cpp-cuda` | NVIDIA GPU | CUDA C++ at build time |

Install `manapy[cpp]` or `manapy[cpp-cuda]` to use the corresponding native
package. The native bindings cover domain setup, field and boundary operations,
advection, diffusion, and advection-diffusion. Mesh partitioning uses `manapy-part`
for all backends. The Numba CUDA advection-diffusion solver supports the four
advection flux schemes in 2D.

The native backends check the geometry API before creating a mesh. The
`manapy-compute` 0.1.0 wheel uses older face normals and boundary distances.
If a compatible wheel is unavailable, install the base package and build the
native modules from this checkout with CMake 3.26 or later, a C++20
compiler, and a CUDA toolkit. The C++ and CUDA sources live in `manapy/c_api/src`.

```bash
python3 -m pip install nanobind
cmake -S manapy/c_api -B build/compute -DMANAPY_BUILD_COMPUTE=ON
cmake --build build/compute --parallel
export PYTHONPATH="$PWD/build/compute${PYTHONPATH:+:$PYTHONPATH}"
```

## High-level API

The `manapy.api` module exposes `Mesh` plus a set of physics models. A mesh can
be generated on the fly (`Mesh.rectangle`, see `manapy.api.meshgen`) or read from
a file, and `mesh.field(name, init=..., bc=...)` creates a solution field.

```python
from manapy.api import Mesh, DiffusionModel, PoissonModel, DarcyModel

mesh = Mesh.rectangle(bounds=((0, 1), (0, 1)), n=(128, 128))

# Advection–diffusion of a scalar
model = DiffusionModel(phi, mesh, velocity=(1.0, 0.0), Dxx=0.01, Dyy=0.01, cfl=0.8, order=2)

# Poisson problem with Dirichlet/Neumann boundary conditions, solved with MUMPS
P = mesh.field("P", bc={"in": ("dirichlet", 20.0), "out": ("dirichlet", 0.0)})
model = PoissonModel(P, mesh, solver="mumps")   # or solver="petsc"

# Darcy (potential) flow transporting a passive tracer
model = DarcyModel(P, mesh, tracer=ne, order=2, cfl=0.8)

model.run(T=0.25, output_every=10)
```

For problems beyond the shipped models, the lower-level solvers in
`manapy.solvers` expose the finite-volume operators directly; see
[`manapy/solvers/ADDING_A_SOLVER.md`](manapy/solvers/ADDING_A_SOLVER.md).

## Examples

Runnable 2D and 3D cases for every solver are in
[`manapy/examples`](manapy/examples). The `*_api.py` files use the high-level API;
the others drive the solvers directly. Mesh sources (gmsh `.geo`) are in
[`meshes/geo`](meshes/geo) — generate a mesh with, e.g.,
`gmsh -2 meshes/geo/uns_square.geo -o meshes/geo/uns_square.msh`.

## Tests

```bash
python3 -m pytest tests                 # serial
mpirun -n 4 python3 -m pytest tests     # parallel paths
```

To compare the five compute backends directly, run the following from the
repository root with the compatible native modules, CUDA, CuPy and MPI available.

```bash
python3 -m pytest -q tests/test_backend_parity.py --require-all-backends
```

Each case compares the results from Numba, C++, Numba-CUDA and C++-CUDA with
a Python run on the same mesh. The comparisons cover geometry, reconstruction,
transport over three time steps, Poisson assembly and solutions, and halo
exchange on two MPI ranks. The strict option makes a missing backend fail the run.

## Documentation

The full documentation (installation, usage, API reference) is built with Sphinx
from the [`docs/`](docs) directory:

```bash
python3 -m pip install -r docs/requirements.txt
sphinx-build -b html docs/source docs/_build/html
```

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for how to
report bugs, ask questions, and submit pull requests.

## License

`manapy` is released under the [MIT License](LICENCE).
