from mpi4py import MPI
import argparse
import os
import timeit
import numpy as np
from manapy.domain import Domain, Partitioning
from manapy.solvers.advec.tools_utils_compute import initialisation_gaussian_2d
from manapy.solvers.advec.system import AdvectionSolver
from manapy.core.Variable import Variable


COMM = MPI.COMM_WORLD
SIZE = COMM.Get_size()
RANK = COMM.Get_rank()
start = timeit.default_timer()


try:
  MESH_DIR = os.environ['MESH_DIR']
except KeyError:
  BASE_DIR = os.path.dirname(os.path.realpath(__file__))
  BASE_DIR = os.path.join(BASE_DIR, '..', '..', '..', '..')
  MESH_DIR = os.path.join(BASE_DIR, 'meshes', 'geo')

filename = "uns_square.msh"
dim = 2
mesh_path = os.path.join(MESH_DIR, filename)

parser = argparse.ArgumentParser(description="Run the 2D advection example.")
parser.add_argument("--backend", choices=("python", "numba", "cpp", "numba-cuda", "cpp-cuda"),
                    default="numba", help="compute backend (default: numba)")
domain = Domain.create_domain(mesh_path, dim, Partitioning.Par_Nodal,
                              recreate=True, backend=parser.parse_args().backend)
backend = domain.backend
faces = domain.faces
cells = domain.cells
halos = domain.halos
nodes = domain.nodes

nbnodes = domain.nbnodes
nbfaces = domain.nbfaces
nbcells = domain.nbcells

end = timeit.default_timer()

tt = COMM.reduce(end - start, op=MPI.MAX, root=0)
if RANK == 0:
  print("Time to create the domain", tt)

if RANK == 0: print("Start Computation ...")
time = 0
tfinal = .25
miter = 0
niter = 1
Pinit = 2.
saving_at_node = 0

boundaries = {"in": "dirichlet",
              "out": "dirichlet",
              "upper": "neumann",
              "bottom": "neumann"
              }
values = {"in": Pinit,
          "out": 0.,
          }

ne = Variable(domain=domain, limiter='vanalbada')
u = Variable(domain=domain)
v = Variable(domain=domain)
P = Variable(domain=domain)

S = AdvectionSolver(ne, vel=(u, v), order=2, cfl=0.8)

fields = (ne, u, v, P)
field_names = ["ne", "u", "v", "P"]
# The Gaussian initializer expects host arrays.
initial = [np.empty(field.cell.shape, dtype=field.cell.dtype) if backend.is_gpu else field.cell
           for field in fields]
initialisation_gaussian_2d(*initial, np.asarray(cells.center), Pinit)
if backend.is_gpu:
  for field, data in zip(fields, initial):
    backend.copy(field.cell, data)
f = lambda x, y, z: Pinit * (1. - x)
COMM.Barrier()

ts = MPI.Wtime()

if RANK == 0: print("Start While loop ...")


while time < tfinal:

  backend.assign(u.face, 2.)
  backend.assign(v.face, 0.)

  u.interpolate_facetocell()
  v.interpolate_facetocell()

  d_t = S.stepper()
  tot = int(tfinal / d_t / 50) + 1

  time = time + d_t

  S.compute_fluxes()
  S.compute_new_val()

  if niter == 1 or niter % tot == 0:
    if saving_at_node:
      ne.update_halo_value()
      ne.update_ghost_value()
      ne.interpolate_celltonode()

      u.update_halo_value()
      u.update_ghost_value()
      u.interpolate_celltonode()

      v.update_halo_value()
      v.update_ghost_value()
      v.interpolate_celltonode()

      domain.save_on_node_multi(field_names, [backend.to_host(field.node) for field in fields],
                                d_t, time, niter, miter)
    else:
      domain.save_on_cell_multi(field_names, [backend.to_host(field.cell) for field in fields],
                                d_t, time, niter, miter)
    miter += 1

  niter += 1

te = MPI.Wtime()

tt = COMM.reduce(te - ts, op=MPI.MAX, root=0)
if RANK == 0:
  print("Time to do calculation", tt)

