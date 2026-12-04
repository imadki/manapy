from mpi4py import MPI
import numpy as np
import numpy.typing as npt

"""
Define for symmetrical communication.
"""
class NeighborCommunication:
  def __init__(self, neighbors: 'int[:]', send_counts: 'int[:]', send_indices: 'int[:]'):
    self.size = MPI.COMM_WORLD.Get_size()
    self.rank = MPI.COMM_WORLD.Get_rank()
    self.cache = {}
    self.neighbors: npt.NDArray[np.uint32]
    self.send_counts: npt.NDArray[np.uint32]
    self.send_indices: npt.NDArray[np.uint32]
    self.recv_counts: npt.NDArray[np.uint32]
    self.recv_total: int
    self.graph_comm:  MPI.Distgraphcomm

    if self.size == 1:
      self.neighbors = np.array([0], dtype=np.uint32)
      self.send_counts = np.zeros(1, dtype=np.uint32)
      self.send_indices = np.zeros(1, dtype=np.uint32)
      self.recv_counts = np.zeros(1, dtype=np.uint32)
      self.recv_total = 0
      self.graph_comm = MPI.COMM_WORLD.Create_dist_graph_adjacent(
        sources=self.neighbors,
        destinations=self.neighbors,
        sourceweights=None, destweights=None
      )
    else:
      # Check of send_counts and send_indices are will construct.
      if np.sum(send_counts) != len(send_indices):
        raise ValueError("Mismatch: send_counts sum != send_data size")

      self.neighbors = neighbors.astype(np.uint32)
      self.send_counts = send_counts.astype(np.uint32)
      self.send_indices = send_indices.astype(np.uint32)

      # --- Create graph communicator ---
      self.graph_comm = MPI.COMM_WORLD.Create_dist_graph_adjacent(
        sources=neighbors,
        destinations=neighbors,
        sourceweights=None, destweights=None
      )

      # Each neighbour sends one row count, including zero.
      rcount = np.zeros(len(neighbors), dtype=np.uint32)
      self.graph_comm.Neighbor_alltoall([self.send_counts, 1, MPI.UINT32_T], [rcount, 1, MPI.UINT32_T])
      self.recv_counts = rcount
      self.recv_total = int(rcount.sum())

  def _counts_and_offsets(self, width):
    if width not in self.cache:
      send = self.send_counts.astype(np.intp) * width
      recv = self.recv_counts.astype(np.intp) * width
      self.cache[width] = ((send, np.cumsum(send) - send),
                           (recv, np.cumsum(recv) - recv))
    return self.cache[width]

  def _buffers(self, data, recv):
    if data.ndim not in (1, 2):
      raise ValueError("Only 1D or 2D arrays are supported")
    mpi_type = MPI._typedict.get(data.dtype.char)
    if mpi_type is None:
      raise TypeError(f"Unsupported dtype {data.dtype}")
    width = 1 if data.ndim == 1 else data.shape[1]
    send_layout, recv_layout = self._counts_and_offsets(width)
    return ((np.ascontiguousarray(data[self.send_indices]), send_layout, mpi_type),
            (recv, recv_layout, mpi_type))

  def exchange(self, data, recv_buffer=None):
    if recv_buffer is None:
      recv_buffer = np.empty((self.recv_total, *data.shape[1:]), dtype=data.dtype)
    if self.size > 1:
      # Also collective on ranks with zero neighbours in the physical-face graph.
      self.graph_comm.Neighbor_alltoallv(*self._buffers(data, recv_buffer))
    return recv_buffer

  def immediate_exchange(self, data, recv_buffer):
    if self.size == 1:
      return MPI.REQUEST_NULL
    return self.graph_comm.Ineighbor_alltoallv(*self._buffers(data, recv_buffer))
