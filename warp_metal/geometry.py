"""Warp's spatial structures on Metal: HashGrid (built on the GPU), Mesh and Bvh.

Kernels receive these as an opaque `wp.uint64` id. Here the id is the GPU address of a descriptor
struct laid out exactly like Warp's native one (HashGrid_t, Mesh, BVH), whose array pointers are GPU
addresses of Metal buffers. The device-side query code is Warp's own header, converted by headers.py.
runtime.register_handle() tells launches which buffers sit behind each id.

Contract:
    HashGrid(dim_x, dim_y, dim_z, device=None, dtype=wp.float32)   same API as wp.HashGrid
        .build(points, radius, groups=None)    asynchronous, stream-ordered GPU build
        .reserve(num_points, with_groups=False)
        .id                                    pass as a wp.uint64 kernel argument
"""

from __future__ import annotations

import ctypes
import struct

import Metal
import numpy as np
import warp as wp

from . import runtime
from .runtime import HEADER, dev

_RW = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite
_SCAN_BLOCK = 1024  # elements per threadgroup in the prefix scan (one per thread)
_RS_BLOCK = 1024    # points per radix-sort block (RS_BLOCK in the kernels)


# ---------------------------------------------------------------- raw MSL kernels on the shared stream
_libs: dict[str, object] = {}
_psos: dict[tuple[str, str], object] = {}


def _pso(src_name: str, src: str, fn: str):
    key = (src_name, fn)
    p = _psos.get(key)
    if p is None:
        lib = _libs.get(src_name)
        if lib is None:
            lib, err = dev.newLibraryWithSource_options_error_(src, Metal.MTLCompileOptions.new(), None)
            if lib is None:
                raise RuntimeError(f"MSL compile failed for {src_name}:\n{err.localizedDescription()}")
            _libs[src_name] = lib
        p, err = dev.newComputePipelineStateWithFunction_error_(lib.newFunctionWithName_(fn), None)
        if p is None:
            raise RuntimeError(f"pipeline {fn}: {err}")
        _psos[key] = p
    return p


def _enqueue(pso, params: bytes, buffers, threads: int, tg: int = 256):
    """Dispatch `threads` threads of `pso` on runtime's stream, ordered after earlier launches.

    `params` goes to buffer(0) as a constant struct; `buffers` are the MTLBuffers it points into."""
    if threads <= 0:
        return
    s = runtime._stream
    enc = s.encoder()
    if s.dispatches:
        enc.memoryBarrierWithScope_(Metal.MTLBarrierScopeBuffers)
    enc.setComputePipelineState_(pso)
    s.last_pso = pso
    enc.setBytes_length_atIndex_(params, len(params), 0)
    for buf in buffers:
        if id(buf) not in s.resident:
            enc.useResource_usage_(buf, _RW)
            s.resident.add(id(buf))
        s.keep.append(buf)
    tg = min(tg, int(pso.maxTotalThreadsPerThreadgroup()))
    enc.dispatchThreads_threadsPerThreadgroup_((threads, 1, 1), (min(tg, threads), 1, 1))
    s.dispatches += 1
    if s.dispatches >= runtime.AUTO_FLUSH_DISPATCHES:
        s.flush()


def _addr(arr: wp.array | None) -> tuple[int, object | None]:
    """(gpu address, MTLBuffer) of a Metal-backed array, (0, None) for None."""
    if arr is None:
        return 0, None
    hit = runtime._lookup(arr.ptr)
    if hit is None:
        raise ValueError("array is not backed by a Metal buffer; allocate it with warp_metal.empty()/from_numpy()")
    return hit


class _Struct:
    """Packs a little-endian params struct from (format, value) pairs, padding fields to their alignment."""

    def __init__(self):
        self.b = bytearray()

    def add(self, fmt: str, v):
        size = struct.calcsize("<" + fmt)
        self.b += b"\0" * ((-len(self.b)) % size)
        self.b += struct.pack("<" + fmt, v)
        return self

    def bytes(self) -> bytes:
        self.b += b"\0" * ((-len(self.b)) % 8)
        return bytes(self.b)


# ---------------------------------------------------------------- HashGrid
# The descriptor must match the converted header's wp::HashGrid_t<float> byte for byte; the static_asserts
# below fail the build-kernel compile if Warp ever changes the layout.
_HG_DESC = struct.Struct("<QQQQQiiiiiiiiQff")  # 5 pointers, dims, num/max points, max keys, has_groups, pad, context, cell widths
assert _HG_DESC.size == 88

_HG_SRC_TAIL = r"""
static_assert(sizeof(wp::HashGrid) == 88, "HashGrid_t<float> layout changed: update geometry._HG_DESC");
static_assert(__builtin_offsetof(wp::HashGrid, cell_starts) == 24 && __builtin_offsetof(wp::HashGrid, dim_x) == 40, "HashGrid_t layout");
static_assert(__builtin_offsetof(wp::HashGrid, context) == 72 && __builtin_offsetof(wp::HashGrid, cell_width) == 80, "HashGrid_t layout");

using namespace metal;  // build kernels only: the header itself avoids it so wp::min/max win inside wp::

struct hg_params {
    device const float* points;     // contiguous vec3, 12-byte stride
    device const int* groups;       // may be null
    device int* tmp_cells;          // unsorted cell of each point
    device int* ranks;              // arrival order of each point inside its cell
    device atomic_int* counts;      // points per cell
    device int* point_cells;        // sorted cells
    device int* point_ids;          // sorted point ids
    device ulong* point_keys;       // (cell << 32 | group) per sorted slot, grouped builds only
    device int* cell_starts;
    device int* cell_ends;
    device int* block_sums;
    int n;
    int num_cells;
    int dim_x, dim_y, dim_z;
    float cell_width_inv;
    int num_blocks;
};

kernel void hg_clear(constant hg_params& P [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < P.num_cells) atomic_store_explicit(&P.counts[i], 0, memory_order_relaxed);
}

kernel void hg_count(constant hg_params& P [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= P.n) return;
    wp::HashGrid g;  // only the fields hash_grid_index reads
    g.dim_x = P.dim_x; g.dim_y = P.dim_y; g.dim_z = P.dim_z;
    g.cell_width_inv = P.cell_width_inv;
    wp::vec_t<3, float> p(P.points[3 * i], P.points[3 * i + 1], P.points[3 * i + 2]);
    int c = wp::hash_grid_index(g, p);   // the exact function queries use
    P.tmp_cells[i] = c;
    P.ranks[i] = atomic_fetch_add_explicit(&P.counts[c], 1, memory_order_relaxed);
}

// Exclusive scan of one 1024-element block of counts: simdgroup scans, then a scan of the simdgroup totals.
static int block_exclusive_scan(int v, uint lid, uint lane, uint sg, threadgroup int* sums, thread int& total) {
    int x = simd_prefix_exclusive_sum(v);
    if (lane == 31) sums[sg] = x + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        int s = sums[lane];
        int sx = simd_prefix_exclusive_sum(s);
        sums[lane] = sx;
        if (lane == 31) sums[32] = sx + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = sums[32];
    int r = x + sums[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);  // sums is reused by the caller's next block
    return r;
}

kernel void hg_scan_blocks(constant hg_params& P [[buffer(0)]], uint gid [[thread_position_in_grid]],
                           uint lid [[thread_position_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sums[33];
    int v = (int)gid < P.num_cells ? atomic_load_explicit(&P.counts[gid], memory_order_relaxed) : 0;
    int total;
    int x = block_exclusive_scan(v, lid, lane, sg, sums, total);
    if ((int)gid < P.num_cells) P.cell_starts[gid] = x;
    if (lid == 0) P.block_sums[tg] = total;
}

// One threadgroup scans all block totals in 1024-wide chunks, carrying the running sum.
kernel void hg_scan_sums(constant hg_params& P [[buffer(0)]], uint lid [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sums[33];
    int carry = 0;
    for (int base = 0; base < P.num_blocks; base += 1024) {
        int i = base + (int)lid;
        int v = i < P.num_blocks ? P.block_sums[i] : 0;
        int total;
        int x = block_exclusive_scan(v, lid, lane, sg, sums, total);
        if (i < P.num_blocks) P.block_sums[i] = x + carry;
        carry += total;
    }
}

kernel void hg_finish_cells(constant hg_params& P [[buffer(0)]], uint c [[thread_position_in_grid]]) {
    if ((int)c >= P.num_cells) return;
    int s = P.cell_starts[c] + P.block_sums[c / 1024];
    P.cell_starts[c] = s;
    P.cell_ends[c] = s + atomic_load_explicit(&P.counts[c], memory_order_relaxed);
}

kernel void hg_scatter(constant hg_params& P [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= P.n) return;
    int c = P.tmp_cells[i];
    int slot = P.cell_starts[c] + P.ranks[i];
    P.point_ids[slot] = (int)i;
    P.point_cells[slot] = c;
}

// Atomic arrival order inside a cell is nondeterministic. Sort each cell's ids (by group bits, then id)
// so neighbour iteration order, and with it every float sum over neighbours, matches Warp's stable sort.
static inline ulong hg_sort_key(constant hg_params& P, int id) {
    uint g = P.groups ? (uint)P.groups[id] : 0u;
    return ((ulong)g << 32) | (ulong)(uint)id;
}

kernel void hg_sort_cells(constant hg_params& P [[buffer(0)]], uint c [[thread_position_in_grid]]) {
    if ((int)c >= P.num_cells) return;
    int start = P.cell_starts[c], end = P.cell_ends[c];
    for (int i = start + 1; i < end; ++i) {
        int id = P.point_ids[i];
        ulong k = hg_sort_key(P, id);
        int j = i - 1;
        while (j >= start && hg_sort_key(P, P.point_ids[j]) > k) {
            P.point_ids[j + 1] = P.point_ids[j];
            --j;
        }
        P.point_ids[j + 1] = id;
    }
    if (P.point_keys) {
        for (int i = start; i < end; ++i)
            P.point_keys[i] = wp::hash_grid_point_key((int)c, P.groups[P.point_ids[i]]);
    }
}

// ---- Ungrouped builds: O(points), not O(cells). A 128^3 grid has 2.1M cells; clearing and scanning them
// every build cost about 1 ms whatever the point count. Instead: clear only the cells the previous build
// filled (empty cells keep cell_starts == cell_ends), radix-sort (cell, id) pairs by cell, and mark each
// cell's run in the sorted order. LSD radix passes are stable, so ids stay ascending inside a cell, the
// order Warp's own build produces.
struct rs_params {
    device const float* points;
    device int* keys_in;   device int* vals_in;     // this pass's input (cell, point id)
    device int* keys_out;  device int* vals_out;    // this pass's output
    device int* hist;                               // 256 digit counts per block, digit-major
    device int* cell_starts;
    device int* cell_ends;
    device const int* prev_cells;                   // previous build's sorted cells
    int n;
    int prev_n;
    int shift;
    int num_blocks;
    int dim_x, dim_y, dim_z;
    float cell_width_inv;
};
constant int RS_BLOCK = 1024;  // elements per radix block

kernel void hg_reset_prev(constant rs_params& P [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= P.prev_n) return;
    int c = P.prev_cells[i];
    P.cell_starts[c] = 0;
    P.cell_ends[c] = 0;
}

kernel void hg_keys(constant rs_params& P [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= P.n) return;
    wp::HashGrid g;  // only the fields hash_grid_index reads
    g.dim_x = P.dim_x; g.dim_y = P.dim_y; g.dim_z = P.dim_z;
    g.cell_width_inv = P.cell_width_inv;
    wp::vec_t<3, float> p(P.points[3 * i], P.points[3 * i + 1], P.points[3 * i + 2]);
    P.keys_out[i] = wp::hash_grid_index(g, p);   // the exact function queries use
    P.vals_out[i] = (int)i;
}

// Digit histogram of one block: hist[digit * num_blocks + block], so one exclusive scan over the whole
// array gives every (digit, block) its first output slot.
kernel void hg_rs_hist(constant rs_params& P [[buffer(0)]], uint lid [[thread_position_in_threadgroup]],
                       uint blk [[threadgroup_position_in_grid]], uint nt [[threads_per_threadgroup]]) {
    threadgroup atomic_int h[256];
    for (uint d = lid; d < 256; d += nt) atomic_store_explicit(&h[d], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int base = (int)blk * RS_BLOCK, end = min(base + RS_BLOCK, P.n);
    for (int i = base + (int)lid; i < end; i += (int)nt)
        atomic_fetch_add_explicit(&h[(P.keys_in[i] >> P.shift) & 255], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lid; d < 256; d += nt) P.hist[d * P.num_blocks + blk] = atomic_load_explicit(&h[d], memory_order_relaxed);
}

// Exclusive scan of hist (256 * num_blocks entries) by one threadgroup, 1024 at a time with a carry.
kernel void hg_rs_scan(constant rs_params& P [[buffer(0)]], uint lid [[thread_position_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sums[33];
    const int total_n = 256 * P.num_blocks;
    int carry = 0;
    for (int base = 0; base < total_n; base += 1024) {
        int i = base + (int)lid;
        int v = i < total_n ? P.hist[i] : 0;
        int total;
        int x = block_exclusive_scan(v, lid, lane, sg, sums, total);
        if (i < total_n) P.hist[i] = x + carry;
        carry += total;
    }
}

// Stable scatter. The block is split into RS_SG contiguous slices, one per simdgroup. Each simdgroup
// walks its slice 32 elements at a time, in order; lanes with the same digit find each other with ballots,
// one per digit bit (Metal has no match-any), and rank by lane. Pass 1 counts each slice's digits; a
// prefix over slices turns the block's offset from the scan into each slice's first slot per digit; pass 2
// scatters. (One simdgroup per block took 0.83 ms a pass at 1M points.)
constant int RS_SG = 8;                       // simdgroups per block: 256 threads
constant int RS_SLICE = RS_BLOCK / RS_SG;     // elements per simdgroup

static inline uint rs_match(uint d) {         // lanes whose digit equals this lane's
    uint eq = 0xffffffffu;
    for (int b = 0; b < 9; ++b) {
        const bool bit = (d >> b) & 1u;
        const uint m = uint(ulong(simd_vote::vote_t(simd_ballot(bit))));
        eq &= bit ? m : ~m;
    }
    return eq;
}

kernel void hg_rs_scatter(constant rs_params& P [[buffer(0)]], uint lid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint blk [[threadgroup_position_in_grid]]) {
    threadgroup int slot[RS_SG][256];
    for (uint d = lid; d < 256; d += 32 * RS_SG)
        for (int s = 0; s < RS_SG; ++s) slot[s][d] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int base = (int)blk * RS_BLOCK + (int)sg * RS_SLICE;
    const int end = min(base + RS_SLICE, P.n);
    const uint below = (1u << lane) - 1u;
    for (int i0 = base; i0 < end; i0 += 32) {          // pass 1: digit counts of this slice
        const int i = i0 + (int)lane;
        const uint d = i < end ? (uint(P.keys_in[i]) >> P.shift) & 255u : 256u;  // 256: matches no digit
        const uint eq = rs_match(d);
        if (d < 256u && (eq >> lane) == 1u) slot[sg][d] += popcount(eq);       // the last lane with this digit
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lid; d < 256; d += 32 * RS_SG) {    // first slot of each digit in each slice
        int run = P.hist[d * P.num_blocks + blk];
        for (int s = 0; s < RS_SG; ++s) { const int c = slot[s][d]; slot[s][d] = run; run += c; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i0 = base; i0 < end; i0 += 32) {          // pass 2: scatter, in order
        const int i = i0 + (int)lane;
        const bool valid = i < end;
        const int key = valid ? P.keys_in[i] : 0;
        const int val = valid ? P.vals_in[i] : 0;
        const uint d = valid ? (uint(key) >> P.shift) & 255u : 256u;
        const uint eq = rs_match(d);
        const int start = valid ? slot[sg][d] : 0;
        if (valid) {
            const int dst = start + popcount(eq & below);
            P.keys_out[dst] = key;
            P.vals_out[dst] = val;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);  // every lane has read slot[sg][d]
        if (valid && (eq >> lane) == 1u) slot[sg][d] = start + popcount(eq);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void hg_mark_cells(constant rs_params& P [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= P.n) return;
    const int c = P.keys_in[i];
    if (i == 0 || P.keys_in[i - 1] != c) P.cell_starts[c] = (int)i;
    if ((int)i == P.n - 1 || P.keys_in[i + 1] != c) P.cell_ends[c] = (int)i + 1;
}
"""


def _hg_pso(fn: str):
    p = _psos.get(("hashgrid", fn))  # look up first: building the ~1 MB source string costs ~20 us per call
    return p if p is not None else _pso("hashgrid", HEADER + _HG_SRC_TAIL, fn)


class HashGrid:
    """Metal counterpart of wp.HashGrid; `.id` is the GPU address of a wp::HashGrid_t<float>."""

    def __init__(self, dim_x, dim_y, dim_z, device=None, dtype=None):
        if dtype not in (None, wp.float32):
            raise NotImplementedError("warp_metal HashGrid supports float32 points only (Apple GPUs have no fp64)")
        dim_x, dim_y, dim_z = int(dim_x), int(dim_y), int(dim_z)
        if min(dim_x, dim_y, dim_z) <= 0:
            raise RuntimeError("Hash grid dimensions must be positive")
        if dim_x * dim_y * dim_z > (1 << 31) - 1:
            raise RuntimeError("Hash grid cell count exceeds supported limit")
        self.dtype = wp.float32
        self.device = "metal"
        self.dim = (dim_x, dim_y, dim_z)
        self.num_cells = dim_x * dim_y * dim_z
        self.num_blocks = -(-self.num_cells // _SCAN_BLOCK)
        self.cell_starts = runtime.zeros(self.num_cells, wp.int32)
        self.cell_ends = runtime.zeros(self.num_cells, wp.int32)
        self.counts = None       # per-cell scratch for grouped builds only, allocated on first use
        self.block_sums = None
        self.hist = None         # radix digit counts, 256 per block of points
        self._last_n = 0         # points in the previous build: their cells are the ones to clear
        # bits of a cell index: LSD radix passes of 8 bits each
        self._radix_passes = -(-max(1, (self.num_cells - 1).bit_length()) // 8)
        self._desc = runtime.zeros(_HG_DESC.size // 4, wp.int32)
        self.id = _addr(self._desc)[0]
        self.max_points = 0
        self.max_keys = 0
        self.point_keys = None
        self.groups = None
        self.reserved = False
        self._reserve(1)
        self._write_desc(0, 1.0, False)

    @classmethod
    def from_warp(cls, grid: "wp.HashGrid") -> "HashGrid":
        """A Metal grid with the same dimensions as a Warp CPU grid (e.g. Newton's model.particle_grid).
        Its contents are rebuilt by the next build(), which callers do every step."""
        if grid.dtype not in (None, wp.float32):
            raise NotImplementedError("only float32 hash grids can move to Metal")
        return cls(grid._dim_x, grid._dim_y, grid._dim_z)

    def _reserve(self, n: int, with_groups: bool = False):
        if n > self.max_points:
            cap = max(n, int(self.max_points * 1.5))
            self.point_cells = runtime.zeros(cap, wp.int32)
            self.point_ids = runtime.zeros(cap, wp.int32)
            self.tmp_cells = runtime.empty(cap, wp.int32)
            self.ranks = runtime.empty(cap, wp.int32)
            self.hist = runtime.empty(256 * -(-cap // _RS_BLOCK), wp.int32)
            self.max_points = cap
        if with_groups and self.max_keys < self.max_points:
            self.point_keys = runtime.zeros(self.max_points, wp.uint64)
            self.max_keys = self.max_points

    def reserve(self, num_points, with_groups=False):
        self._reserve(int(num_points), with_groups)
        self.reserved = True

    def _buffers(self):
        arrs = [self.cell_starts, self.cell_ends, self.counts, self.block_sums, self._desc, self.hist,
                self.point_cells, self.point_ids, self.tmp_cells, self.ranks, self.point_keys]
        return [_addr(a)[1] for a in arrs if a is not None]

    def _write_desc(self, n: int, radius: float, grouped: bool):
        keys = _addr(self.point_keys)[0] if grouped else 0
        raw = _HG_DESC.pack(
            _addr(self.point_cells)[0], _addr(self.point_ids)[0], keys,
            _addr(self.cell_starts)[0], _addr(self.cell_ends)[0],
            *self.dim, n, self.max_points, self.max_keys if grouped else 0, int(grouped), 0,
            0, float(np.float32(radius)), float(np.float32(1.0) / np.float32(radius)))
        # stream-ordered write: launches already queued keep seeing the previous build's descriptor
        if not runtime._gpu_fill(self._desc, raw):
            raise RuntimeError("could not enqueue hash grid descriptor write")
        runtime.register_handle(self.id, self._buffers())

    def build(self, points: wp.array, radius: float, groups: wp.array | None = None):
        if not wp._src.types.types_equal(points.dtype, wp.vec3):
            raise TypeError(f"Hash grid points should have type vec3, got {points.dtype}")
        if radius <= 0.0:
            raise ValueError(f"Hash grid cell width must be positive, got {radius}")
        if points.ndim > 1 or not points.is_contiguous:
            raise ValueError("warp_metal HashGrid.build needs a contiguous 1D vec3 array")
        if groups is not None and (groups.dtype != wp.int32 or groups.size != points.size):
            raise RuntimeError("groups should be an int32 array with one entry per point")
        n = points.shape[0]
        grouped = groups is not None
        cw_inv = float(np.float32(1.0) / np.float32(radius))
        pts_addr, pts_buf = _addr(points) if n else (0, None)
        if grouped:
            self._build_grouped(points, groups, n, cw_inv, pts_addr, pts_buf)
        else:
            self._build_sorted(n, cw_inv, pts_addr, pts_buf)
        self._write_desc(n, radius, grouped)
        self._last_n = n
        self.reserved = True

    def _rs_params(self, pts=0, kin=0, vin=0, kout=0, vout=0, prev=0, n=0, prev_n=0, shift=0, nb=0, cw_inv=1.0) -> bytes:
        return (_Struct().add("Q", pts).add("Q", kin).add("Q", vin).add("Q", kout).add("Q", vout)
                .add("Q", _addr(self.hist)[0]).add("Q", _addr(self.cell_starts)[0]).add("Q", _addr(self.cell_ends)[0])
                .add("Q", prev).add("i", n).add("i", prev_n).add("i", shift).add("i", nb)
                .add("i", self.dim[0]).add("i", self.dim[1]).add("i", self.dim[2]).add("f", cw_inv).bytes())

    def _build_sorted(self, n: int, cw_inv: float, pts_addr: int, pts_buf):
        """O(points) build: clear the previous build's cells, radix-sort (cell, id) by cell, mark runs."""
        if self._last_n:  # before any reallocation: reads the previous build's sorted cells
            prev = self.point_cells
            _enqueue(_hg_pso("hg_reset_prev"), self._rs_params(prev=_addr(prev)[0], prev_n=self._last_n),
                     self._buffers(), self._last_n)
        self.groups = None
        self._reserve(max(n, 1))
        if n == 0:
            return
        bufs = self._buffers() + [pts_buf]
        nb = -(-n // _RS_BLOCK)
        work = (self.tmp_cells, self.ranks)
        final = (self.point_cells, self.point_ids)
        # an odd number of passes ends in the buffer it didn't start in: start where the result lands last
        cur, nxt = (work, final) if self._radix_passes % 2 else (final, work)
        a = lambda pair: (_addr(pair[0])[0], _addr(pair[1])[0])
        _enqueue(_hg_pso("hg_keys"), self._rs_params(pts=pts_addr, kout=a(cur)[0], vout=a(cur)[1], n=n, cw_inv=cw_inv), bufs, n)
        for p in range(self._radix_passes):
            prm = self._rs_params(kin=a(cur)[0], vin=a(cur)[1], kout=a(nxt)[0], vout=a(nxt)[1], n=n, shift=8 * p, nb=nb)
            _enqueue(_hg_pso("hg_rs_hist"), prm, bufs, nb * 256, tg=256)
            _enqueue(_hg_pso("hg_rs_scan"), prm, bufs, _SCAN_BLOCK, tg=_SCAN_BLOCK)
            _enqueue(_hg_pso("hg_rs_scatter"), prm, bufs, nb * 256, tg=256)  # RS_SG simdgroups per block
            cur, nxt = nxt, cur
        assert cur is final
        _enqueue(_hg_pso("hg_mark_cells"), self._rs_params(kin=a(final)[0], n=n), bufs, n)

    def _build_grouped(self, points, groups, n: int, cw_inv: float, pts_addr: int, pts_buf):
        """Grouped builds: counting sort over all cells, then each cell sorted by (group, id) as Warp does.
        O(cells) per build; grouped grids are rare."""
        if self.counts is None:
            self.counts = runtime.zeros(self.num_cells, wp.int32)
            self.block_sums = runtime.zeros(max(self.num_blocks, 1), wp.int32)
        self._reserve(max(n, 1), True)
        self.groups = groups
        grp_addr, grp_buf = _addr(groups)
        a = {k: _addr(getattr(self, k))[0] for k in
             ("tmp_cells", "ranks", "counts", "point_cells", "point_ids", "cell_starts", "cell_ends", "block_sums")}
        params = (_Struct().add("Q", pts_addr).add("Q", grp_addr).add("Q", a["tmp_cells"]).add("Q", a["ranks"])
                  .add("Q", a["counts"]).add("Q", a["point_cells"]).add("Q", a["point_ids"])
                  .add("Q", _addr(self.point_keys)[0])
                  .add("Q", a["cell_starts"]).add("Q", a["cell_ends"]).add("Q", a["block_sums"])
                  .add("i", n).add("i", self.num_cells).add("i", self.dim[0]).add("i", self.dim[1])
                  .add("i", self.dim[2]).add("f", cw_inv).add("i", self.num_blocks).bytes())
        bufs = self._buffers() + [b for b in (pts_buf, grp_buf) if b is not None]
        C = self.num_cells
        _enqueue(_hg_pso("hg_clear"), params, bufs, C)
        _enqueue(_hg_pso("hg_count"), params, bufs, n)
        _enqueue(_hg_pso("hg_scan_blocks"), params, bufs, self.num_blocks * _SCAN_BLOCK, tg=_SCAN_BLOCK)
        _enqueue(_hg_pso("hg_scan_sums"), params, bufs, _SCAN_BLOCK, tg=_SCAN_BLOCK)
        _enqueue(_hg_pso("hg_finish_cells"), params, bufs, C)
        _enqueue(_hg_pso("hg_scatter"), params, bufs, n)
        _enqueue(_hg_pso("hg_sort_cells"), params, bufs, C)

    def __del__(self):
        try:
            runtime.unregister_handle(self.id)
        except Exception:
            pass


# ---------------------------------------------------------------- Mesh / Bvh
# Warp builds the BVH on the CPU (its own builder, reading the Metal-backed points directly through
# unified memory). We mirror the native host struct into a GPU descriptor: user arrays already in Metal
# memory are referenced in place, Warp's internal arrays (nodes, bounds, solid-angle props) are copied
# into Metal buffers. Field offsets come from the converted header itself, compiled for Metal, so a
# layout change in Warp can't silently desync host and device.
_LAYOUT_FIELDS = {
    "BVH": ["node_lowers", "node_uppers", "node_parents", "node_counts", "primitive_indices", "max_depth",
            "max_nodes", "num_nodes", "num_leaf_nodes", "root", "item_lowers", "item_uppers", "item_groups",
            "num_items", "leaf_size", "constructor_type", "context"],
    "Mesh": ["points", "velocities", "indices", "lowers", "uppers", "solid_angle_props", "num_points",
             "num_tris", "bvh", "context", "average_edge_length"],
}
_LAYOUT_SIZES = ["BVH", "Mesh", "BVHPackedNodeHalf", "SolidAngleProps", "array_t<wp::vec3>"]
_layout: dict | None = None


def _layout_info() -> dict:
    """{'BVH': {field: offset, ..., '__size__': n}, 'Mesh': {...}, 'BVHPackedNodeHalf': size, ...}"""
    global _layout
    if _layout is not None:
        return _layout
    writes, keys = [], []
    for st, fields in _LAYOUT_FIELDS.items():
        for f in fields:
            keys.append((st, f)); writes.append(f"__builtin_offsetof(wp::{st}, {f})")
    for t in _LAYOUT_SIZES:
        keys.append((t, "__size__")); writes.append(f"sizeof(wp::{t})")
    src = HEADER + ("\nkernel void geo_layout(constant ulong& out_addr [[buffer(0)]]) {\n"
                    "    device int* out = (device int*)out_addr;\n") + "".join(
        f"    out[{i}] = (int)({w});\n" for i, w in enumerate(writes)) + "}\n"
    out = runtime.zeros(len(writes), wp.int32)
    _enqueue(_pso("layout", src, "geo_layout"), struct.pack("<Q", _addr(out)[0]), [_addr(out)[1]], 1, tg=1)
    runtime.synchronize_all()
    vals = runtime._np_view(out).tolist()
    _layout = {}
    for (st, f), v in zip(keys, vals):
        _layout.setdefault(st, {})[f] = v
    return _layout


def _u64(raw, off) -> int:
    return struct.unpack_from("<Q", raw, off)[0]


def _i32(raw, off) -> int:
    return struct.unpack_from("<i", raw, off)[0]


class _Mirror:
    """Copies of Warp-internal host arrays in Metal memory, keyed by field, reused across refits."""

    def __init__(self):
        self.arrays: dict[str, wp.array] = {}

    def gpu(self, key: str, ptr: int, nbytes: int) -> int:
        if not ptr:
            return 0
        hit = runtime._lookup(ptr)
        if hit is not None:  # already Metal memory (a user array): reference in place
            self.arrays.pop(key, None)
            self.arrays["ref:" + key] = hit[1]
            return hit[0]
        a = self.arrays.get(key)
        if a is None or a.shape[0] < nbytes:
            a = runtime.empty(max(nbytes, 4), wp.uint8)
            self.arrays[key] = a
        ctypes.memmove(a.ptr, ptr, nbytes)
        return _addr(a)[0]

    def buffers(self):
        return [v if not isinstance(v, wp.array) else _addr(v)[1] for v in self.arrays.values()]


def _mirror_bvh(raw: bytearray, base: int, L: dict, m: _Mirror, prefix: str):
    """Rewrite the BVH embedded at `base` in `raw` (host bytes) to GPU addresses."""
    B = L["BVH"]
    node = L["BVHPackedNodeHalf"]["__size__"]
    max_nodes, num_items = _i32(raw, base + B["max_nodes"]), _i32(raw, base + B["num_items"])
    sizes = {"node_lowers": node * max_nodes, "node_uppers": node * max_nodes, "node_parents": 4 * max_nodes,
             "node_counts": 4 * max_nodes, "primitive_indices": 4 * num_items, "root": 4,
             "item_lowers": 12 * num_items, "item_uppers": 12 * num_items, "item_groups": 4 * num_items}
    for f, nbytes in sizes.items():
        struct.pack_into("<Q", raw, base + B[f], m.gpu(prefix + f, _u64(raw, base + B[f]), nbytes))
    struct.pack_into("<Q", raw, base + B["context"], 0)


class _Geometry:
    """Shared plumbing: a descriptor buffer whose GPU address is the kernel-facing id."""

    def _publish(self, raw: bytes):
        if self._desc is None or self._desc.shape[0] * 4 < len(raw):  # shape is in int32 words
            self._desc = runtime.zeros(len(raw) // 4, wp.int32)
            if getattr(self, "id", None):
                runtime.unregister_handle(self.id)
            self.id = _addr(self._desc)[0]
        if not runtime._gpu_fill(self._desc, bytes(raw)):  # stream-ordered, like the hash grid's
            raise RuntimeError("could not enqueue descriptor write")
        runtime.register_handle(self.id, [_addr(self._desc)[1], *self._mirror.buffers(), *self._extra_buffers()])

    def _extra_buffers(self):
        return []

    def __del__(self):
        try:
            runtime.unregister_handle(self.id)
        except Exception:
            pass


def _metal(a):
    """`a` itself if it is Metal-backed, else a Metal copy (Warp's CPU builder reads it through unified memory)."""
    if a is None or runtime.is_metal_array(a):
        return a
    return runtime.clone(a)


class Mesh(_Geometry):
    """Metal counterpart of wp.Mesh (same constructor); `.id` is the GPU address of a wp::Mesh."""

    def __init__(self, points, indices, velocities=None, support_winding_number=False, bvh_constructor=None,
                 groups=None, bvh_leaf_size=None, device=None, **kwargs):
        self.points, self.indices, self.velocities = _metal(points), _metal(indices), _metal(velocities)
        self.groups = _metal(groups)
        kw = dict(kwargs)
        if bvh_constructor is not None:
            kw["bvh_constructor"] = bvh_constructor
        if bvh_leaf_size is not None:
            kw["bvh_leaf_size"] = bvh_leaf_size
        if self.groups is not None:
            kw["groups"] = self.groups
        runtime.synchronize_all()  # Warp's CPU builder reads points written by earlier GPU launches
        self._host = wp._src.types.Mesh(points=self.points, indices=self.indices, velocities=self.velocities,
                             support_winding_number=support_winding_number, **kw)
        self.device = "metal"
        self._mirror, self._desc, self.id = _Mirror(), None, 0
        self._support_winding_number = support_winding_number
        self._upload()

    @classmethod
    def from_warp(cls, mesh: "wp.Mesh") -> "Mesh":
        """Mirror an existing Warp CPU mesh whose arrays are Metal-backed (no rebuild)."""
        self = cls.__new__(cls)
        self.points, self.indices, self.velocities = mesh.points, mesh.indices, mesh.velocities
        self.groups = None
        self._host, self.device = mesh, "metal"
        self._mirror, self._desc, self.id = _Mirror(), None, 0
        self._upload()
        return self

    def _extra_buffers(self):
        return [_addr(a)[1] for a in (self.points, self.indices, self.velocities) if a is not None and a.ptr]

    def _upload(self):
        L = _layout_info()
        M = L["Mesh"]
        raw = bytearray(ctypes.string_at(self._host.id, M["__size__"] if "__size__" in M else L["Mesh"]["__size__"]))
        num_tris = _i32(raw, M["num_tris"])
        at = L["array_t<wp::vec3>"]["__size__"]
        for f in ("points", "velocities", "indices"):  # array_t: data, grad pointers first
            for off in (0, 8):
                ptr = _u64(raw, M[f] + off)
                if ptr:
                    hit = runtime._lookup(ptr)
                    if hit is None:
                        raise ValueError(f"mesh {f} must be Metal-backed")
                    struct.pack_into("<Q", raw, M[f] + off, hit[0])
        assert at > 16
        m = self._mirror
        struct.pack_into("<Q", raw, M["lowers"], m.gpu("lowers", _u64(raw, M["lowers"]), 12 * num_tris))
        struct.pack_into("<Q", raw, M["uppers"], m.gpu("uppers", _u64(raw, M["uppers"]), 12 * num_tris))
        sap = L["SolidAngleProps"]["__size__"] * max(2 * num_tris - 1, 0)
        struct.pack_into("<Q", raw, M["solid_angle_props"], m.gpu("sap", _u64(raw, M["solid_angle_props"]), sap))
        _mirror_bvh(raw, M["bvh"], L, m, "bvh.")
        struct.pack_into("<Q", raw, M["context"], 0)
        self._publish(raw)

    def refit(self):
        """Refit after the points moved (Warp's CPU refit over the shared points, then re-mirror)."""
        runtime.synchronize_all()
        self._host.refit()
        self._upload()


class Bvh(_Geometry):
    """Metal counterpart of wp.Bvh (same constructor); `.id` is the GPU address of a wp::BVH."""

    def __init__(self, lowers, uppers, constructor=None, groups=None, leaf_size=None, device=None, **kwargs):
        self.lowers, self.uppers, self.groups = _metal(lowers), _metal(uppers), _metal(groups)
        kw = dict(kwargs)
        if constructor is not None:
            kw["constructor"] = constructor
        if groups is not None:
            kw["groups"] = self.groups
        if leaf_size is not None:
            kw["leaf_size"] = leaf_size
        runtime.synchronize_all()
        self._host = wp._src.types.Bvh(self.lowers, self.uppers, **kw)
        self.device = "metal"
        self._mirror, self._desc, self.id = _Mirror(), None, 0
        self._upload()

    def _upload(self):
        L = _layout_info()
        raw = bytearray(ctypes.string_at(self._host.id, L["BVH"]["__size__"]))
        _mirror_bvh(raw, 0, L, self._mirror, "")
        self._publish(raw)

    def refit(self):
        runtime.synchronize_all()
        self._host.refit()
        self._upload()


# ---------------------------------------------------------------- install() integration
def _install(patch):
    """Make wp.HashGrid(..., device="metal") return a Metal HashGrid (called by runtime.install())."""
    import warp

    orig = warp.HashGrid

    class _HashGrid(orig):
        def __new__(cls, *args, device=None, **kwargs):
            if runtime._is_metal(device):
                return HashGrid(*args, device=device, **kwargs)
            return orig.__new__(cls, *args, device=device, **kwargs)  # a cls instance, so __init__ runs

    _HashGrid.__name__ = _HashGrid.__qualname__ = "HashGrid"
    patch("HashGrid", _HashGrid)

    for name, metal_cls in (("Mesh", Mesh), ("Bvh", Bvh)):
        base = getattr(warp, name)

        def make(base=base, metal_cls=metal_cls, name=name):
            class Routed(base):
                def __new__(cls, *args, device=None, **kwargs):
                    if runtime._is_metal(device):
                        return metal_cls(*args, device=device, **kwargs)
                    return base.__new__(cls)

            Routed.__name__ = Routed.__qualname__ = name
            return Routed

        patch(name, make())
