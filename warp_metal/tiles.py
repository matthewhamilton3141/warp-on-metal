"""Warp's tile headers (tile.h, tile_reduce.h, ...) converted to MSL.

Contract:
    build_tile_header() -> str   MSL for Warp's tile programming model. Appended after
                                 headers.build_header() only for modules that use tiles.
    arena_bytes(block_dim, shared_bytes, limit=None, scratch=None) -> int
                                 threadgroup memory length the host sets for a tile launch
    scratch_bytes(msl, block_dim) -> int  run-time scratch the generated kernels may allocate

How Warp's CPU tile path maps onto Metal
----------------------------------------
Warp runs tile kernels on the CPU as cooperative blocks of "lanes" (fibers) and reaches the block
runtime through four hooks: wp_cpu_get_thread_idx / get_active_count / get_first_active_lane /
tile_sync. Its CUDA path instead relies on `__shared__` statics inside helper functions, which Metal
forbids ("threadgroup variables cannot be declared in a non-qualified function"). So we take the CPU
branches and implement the hooks with Metal builtins:

    lane index    __metal_get_simdgroup_index_in_threadgroup * simd width + __metal_get_thread_index_in_simdgroup
                  (callable from any function, unlike the [[thread_index_in_threadgroup]] attribute;
                  verified equal to it for 1D threadgroups of 32..1024)
    tile_sync     threadgroup_barrier(mem_threadgroup | mem_device)
    active lanes  the whole threadgroup (launch_tiled always dispatches full blocks)

Shared memory: kernels get a `threadgroup char* [[threadgroup(0)]]` argument sized by the host
(block_dim slots of 4 bytes + the kernel's required shared bytes). Metal places that allocation at
threadgroup address 0, so helpers reach it from `(threadgroup char*)nullptr` without the pointer being
threaded through every call. The kernel must reference its argument once (an anchor store that never
executes) or the compiler drops the allocation. tests/test_tiles.py::test_arena_at_threadgroup_zero
guards this undocumented placement.

Address spaces: pointers in the tile headers point into that arena (threadgroup) unless they come from
an array (`.data.data`, global tiles: device). References default to thread, as in the math headers.
"""

from __future__ import annotations

import pathlib
import re

from . import headers

NATIVE = headers.NATIVE
# tuple.h: multi-dim tile offsets are wp::tuple_t (not in the core header set yet)
# tile_radix_sort.h is left out: its CPU path sorts with malloc'd buffers and 64K-entry tables.
TILE_FILES = ["tuple.h", "tile.h", "tile_fft.h", "tile_matmul.h", "tile_solve.h", "tile_cholesky.h", "tile_lu.h", "tile_ldlt.h",
              "tile_reduce.h", "tile_scan.h"]
ARENA_SLOT_BYTES = 4

PRELUDE = r"""
// ---- warp_metal: block runtime hooks for Warp's CPU tile path (see warp_metal/tiles.py) ----
inline int wp_cpu_get_thread_idx() {
    return int(__metal_get_simdgroup_index_in_threadgroup(uint()) * __metal_get_simdgroup_size(ushort())
               + __metal_get_thread_index_in_simdgroup(uint()));
}
inline int wp_cpu_get_active_count() { return WP_TILE_BLOCK_DIM; }
inline int wp_cpu_get_first_active_lane() { return 0; }
inline void wp_cpu_tile_sync() { metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device); }
inline threadgroup char* wpm_arena() { return (threadgroup char*)nullptr; }

// Warp's atomics on shared tiles (threadgroup memory). Metal has threadgroup int/uint atomics; float
// add/min/max are compare-and-swap loops on the bits (no threadgroup atomic<float> add on this compiler).
namespace wp {
#define WPM_TG(T, p) ((threadgroup metal::atomic<T>*)(p))
#define WPM_R metal::memory_order_relaxed
inline int   atomic_add(int threadgroup* p, int v)   { return metal::atomic_fetch_add_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_add(uint threadgroup* p, uint v) { return metal::atomic_fetch_add_explicit(WPM_TG(uint, p), v, WPM_R); }
inline int   atomic_sub(int threadgroup* p, int v)   { return metal::atomic_fetch_sub_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_sub(uint threadgroup* p, uint v) { return metal::atomic_fetch_sub_explicit(WPM_TG(uint, p), v, WPM_R); }
inline int   atomic_min(int threadgroup* p, int v)   { return metal::atomic_fetch_min_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_min(uint threadgroup* p, uint v) { return metal::atomic_fetch_min_explicit(WPM_TG(uint, p), v, WPM_R); }
inline int   atomic_max(int threadgroup* p, int v)   { return metal::atomic_fetch_max_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_max(uint threadgroup* p, uint v) { return metal::atomic_fetch_max_explicit(WPM_TG(uint, p), v, WPM_R); }
inline int   atomic_and(int threadgroup* p, int v)   { return metal::atomic_fetch_and_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_and(uint threadgroup* p, uint v) { return metal::atomic_fetch_and_explicit(WPM_TG(uint, p), v, WPM_R); }
inline int   atomic_or(int threadgroup* p, int v)    { return metal::atomic_fetch_or_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_or(uint threadgroup* p, uint v)  { return metal::atomic_fetch_or_explicit(WPM_TG(uint, p), v, WPM_R); }
inline int   atomic_xor(int threadgroup* p, int v)   { return metal::atomic_fetch_xor_explicit(WPM_TG(int, p), v, WPM_R); }
inline uint  atomic_xor(uint threadgroup* p, uint v) { return metal::atomic_fetch_xor_explicit(WPM_TG(uint, p), v, WPM_R); }
template <typename F> inline float wpm_tg_float_rmw(float threadgroup* p, F f) {
    threadgroup metal::atomic<uint>* a = WPM_TG(uint, p);
    uint old = metal::atomic_load_explicit(a, WPM_R);
    while (!metal::atomic_compare_exchange_weak_explicit(a, &old, as_type<uint>(f(as_type<float>(old))), WPM_R, WPM_R)) {}
    return as_type<float>(old);
}
inline float atomic_add(float threadgroup* p, float v) { return wpm_tg_float_rmw(p, [&](float x) { return x + v; }); }
inline float atomic_sub(float threadgroup* p, float v) { return wpm_tg_float_rmw(p, [&](float x) { return x - v; }); }
inline float atomic_min(float threadgroup* p, float v) { return wpm_tg_float_rmw(p, [&](float x) { return metal::min(x, v); }); }
inline float atomic_max(float threadgroup* p, float v) { return wpm_tg_float_rmw(p, [&](float x) { return metal::max(x, v); }); }
#undef WPM_TG
#undef WPM_R
}  // namespace wp
#define WP_TILE_LANE_MASK_POPC(mask) metal::popcount(mask)
#define WP_TILE_LANE_MASK_FFS(mask) ((mask) ? metal::ctz(mask) + 1 : 0)
"""

# Warp's tile_shared_storage_t, re-implemented over the threadgroup arena. Same public API
# (bind/init/check/alloc, RAII ctor/dtor) and the same layout as Warp's external-storage mode:
# [WP_TILE_BLOCK_DIM x uint offset slots | dynamic area].
SHARED_STORAGE = r"""
class tile_shared_storage_t {
private:
    // (bare pointers here: the address-space pass makes them threadgroup)
    static inline unsigned int* get_smem_base() { return (unsigned int*)wpm_arena(); }
    static inline char* get_dynamic_smem_base() { return wpm_arena() + WP_TILE_BLOCK_DIM * sizeof(unsigned int); }

public:
    template <typename P> static inline void bind(P) {}
    inline tile_shared_storage_t() { init(); }
    inline ~tile_shared_storage_t() {}
    static inline void init() { get_smem_base()[WP_TILE_THREAD_IDX] = 0; }
    static inline void check() {}
    static inline void* alloc(int num_bytes)
    {
        unsigned int* smem_base = get_smem_base();
        const int lane = WP_TILE_THREAD_IDX;
        const unsigned int offset = smem_base[lane];
        smem_base[lane] = offset + (num_bytes >= 0 ? tile_align(num_bytes) : -tile_align(-num_bytes));
        return get_dynamic_smem_base() + offset;
    }
};
"""


WPM_SIMD_MATMUL_MARKER = "// @@WPM_SIMD_MATMUL@@"


def _replace_class(text: str, name: str, replacement: str) -> str:
    """Replace `class <name> { ... };` (brace matched) with `replacement`."""
    m = re.search(rf"^class {name} \{{", text, re.M)
    if not m:
        raise ValueError(f"class {name} not found")
    depth, i = 0, m.start()
    while True:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = text.index(";", i) + 1
                return text[: m.start()] + replacement + text[end:]
        i += 1


def _source(name: str) -> str:
    text = (NATIVE / name).read_text()
    if name == "tile.h":
        text = _replace_class(text, "tile_shared_storage_t", SHARED_STORAGE)
        # CPU-only declarations: a reserved-register / static storage pointer and a float4 stand-in
        # (MSL has a builtin float4 with the same layout and members)
        text = re.sub(r"struct alignas\(16\) float4 \{[^}]*\};", "", text)
        # Shared tiles' copy_from_global / copy_to_global have a float4 path (dense tile, contiguous rows,
        # 16-byte aligned) that Warp compiles for CUDA only. Metal has float4 and benefits as much: the
        # scalar path computes a coordinate and bounds check per element. Take it on Metal too.
        guard = "#if defined(__CUDA_ARCH__)\n        if constexpr (Layout::Shape::N >= 2) {\n            using Check = tile_vectorized_check_t"
        assert text.count(guard) == 2, "Warp's vectorized tile copy paths moved"
        text = text.replace(guard, guard.replace("#if defined(__CUDA_ARCH__)", "#if 1  // Metal: vectorized copies"))
    if name == "tile_matmul.h":
        # Warp's cooperative scalar GEMM becomes the fallback of SIMD_MATMUL's dispatcher, which is
        # inserted right after the partitioned_gemm namespace (before tile_matmul* use it).
        text = text.replace("inline CUDA_CALLABLE void scalar_matmul(", "inline CUDA_CALLABLE void scalar_matmul_portable(", 1)
        text = text.replace("}  // namespace partitioned_gemm", "}  // namespace partitioned_gemm\n" + WPM_SIMD_MATMUL_MARKER, 1)
    return text


RVALUE_REF = re.compile(r"(?<=[\w>])&&(?=[\s)>,])")  # T&& x: Metal wants an address space on these too


def _qualify_tile(line: str, name: str) -> str:
    code, sep, comment = line.partition("//")
    # reduction/scan functors: by value, so operands may come from the threadgroup arena or registers
    code = code.replace("operator()(const T& a, const T& b) const", "operator()(T a, T b) const")

    code = re.sub(r"\bthread\b", "thread_", code)  # Warp names locals `thread`; it is a Metal keyword
    # ... and `half` (e.g. the FFT butterfly span), a Metal type name; uses as a type (`half x`, `half(`,
    # `<half>`) are left alone and dropped with the other fp16 code
    code = re.sub(r"\bhalf\b(?!\s+[A-Za-z_]|\s*[(>,])", "half_", code)
    code = RVALUE_REF.sub(" thread&&", code)
    code = re.sub(r"(?<=\))&(?= \w+[,)]?\s*$)", " thread&", code)  # `decltype(...)& adj_x,` parameters
    code = re.sub(r"(?<=[\w>])&\s*$", " thread&", code)  # return type split from its function name: `TileOut&`
    # static constexpr arrays inside structs live in the constant address space
    code = re.sub(r"^(\s+)static constexpr (?!constant)(\w+ \w+\[)", r"\1static constexpr constant \2", code)
    # pointers into the shared arena: threadgroup. headers.qualify() makes bare pointers `device`,
    # so mark them first, then restore `device` where the line clearly deals with array memory.
    code = headers.qualify(code, name)
    code = code.replace("metal::wp_cpu_", "::wp_cpu_")  # our hooks, not libm calls
    # string literals (bounds-check labels) live in the constant address space
    code = code.replace("const char device* storage", "const constant char* storage")
    # the global-tile iterator reads strides/offsets copied into thread-local structs
    code = code.replace("const int device* byte_strides, const int device* tile_offset",
                        "const int thread* byte_strides, const int thread* tile_offset")
    return code + sep + comment


ARRAY_CONTEXT = re.compile(r"\.data\.data|\bglobal\b|array_t")
DECLARED = re.compile(r"(\w+)\s*(?:=|$)")
# pointers to tile *objects* (e.g. tile_register_like(this)) point at thread-local structs, not arena data
TILE_OBJECT_PTR = re.compile(r"\b(Tile\w*|tile_\w+_t(?:<[^;()]*?>)?|tile_shared_storage_t) device\*")


# Helpers that take an element pointer from either a global tile (array: device) or a shared tile
# (arena: threadgroup). Metal can't template over address spaces, so each gets a device twin.
TWIN_FUNCS = ("tile_atomic_add_value", "tile_adj_atomic_add_value")


def _add_device_twins(text: str) -> str:
    for name in TWIN_FUNCS:
        m = re.search(rf"^template <typename T> inline CUDA_CALLABLE T {name}\(T threadgroup\* ptr, T value\)\n\{{", text, re.M)
        if not m:
            raise ValueError(f"tile helper {name} not found; Warp's tile.h changed")
        end = text.index("\n}", m.end()) + 2
        fn = text[m.start():end]
        text = text[:end] + "\n" + fn.replace("T threadgroup* ptr", "T device* ptr") + text[end:]
    return text


def _pointers_to_threadgroup(chunk: str) -> str:
    """headers.qualify() made every bare pointer `device`. In tile code most of them point into the shared
    arena (threadgroup). Decide per declaration by origin: initialised from array memory (`.data.data`, or a
    pointer already known to be device) stays device; everything else becomes threadgroup."""
    lines = chunk.splitlines()
    device_vars: set[str] = set()
    out = []
    for i, line in enumerate(lines):
        if "device" not in line:
            out.append(line)
            continue
        stmt = line if line.rstrip().endswith((";", "{", "}")) or i + 1 >= len(lines) else line + " " + lines[i + 1]
        names = set(re.findall(r"\b\w+\b", stmt))
        # A declaration is decided by its initialiser, not its own name: copy_to_global's `dest128` is
        # device, copy_from_global's is threadgroup.
        m = re.search(r"device[*&]\s*(\w+)\s*(?:=|$)", line)
        if m:
            names.discard(m.group(1))
            device_vars.discard(m.group(1))
        is_device = bool(ARRAY_CONTEXT.search(stmt)) or bool(names & device_vars)
        if is_device:
            if m:
                device_vars.add(m.group(1))
        else:
            line = TILE_OBJECT_PTR.sub(r"\1 thread*", line)
            line = line.replace(" device*", " threadgroup*").replace(" device&", " threadgroup&")
        out.append(line)
    text = "\n".join(out)
    text = _add_device_twins(text)
    # tile_shared_t::Storage and wp_block_shared<T> hand out references to arena elements
    text = re.sub(r"(struct Storage \{.*?\n    \};)",
                  lambda m: m.group(1).replace("T thread& operator()", "T threadgroup& operator()"), text, flags=re.S)
    text = re.sub(r"(struct wp_block_shared \{.*?\n\};)",
                  lambda m: m.group(1).replace("T thread& operator*()", "T threadgroup& operator*()"), text, flags=re.S)
    text = re.sub(r"\b(\w+) thread& (\w+) = \*(\w+_holder);", r"\1 threadgroup& \2 = *\3;", text)
    return text


def _inline(name: str, seen: set) -> str:
    if name in seen:
        return ""
    seen.add(name)
    out = []
    for line in _source(name).splitlines():
        m = re.match(r'\s*#include\s+[<"]([^">]+)[">]', line)
        if m:
            inc = m.group(1)
            out.append(_inline(inc, seen) if inc in TILE_FILES else f"// skipped include {inc}")
            continue
        if line.strip() == "#pragma once":
            continue
        out.append(_qualify_tile(line, name))
    return "\n".join(out)


# tile_matmul fast path. Every Warp matmul (forward and backward) funnels through
# partitioned_gemm::scalar_matmul<Accumulate, LayoutA, LayoutB, LayoutC>(A, B, C, alpha, beta) on shared
# tiles with compile-time shapes/strides. _source() renames Warp's version to scalar_matmul_portable; this
# dispatcher sends float tiles whose dims are multiples of 8 (row- or column-major) to simdgroup_matrix 8x8
# multiply-accumulate (Apple GPU matrix hardware, M1-M4), and everything else to Warp's portable code.
# Each simdgroup owns an RU x RV grid of 8x8 output blocks, sized so the work splits evenly (wpm_mm_pick).
SIMD_MATMUL = r"""
namespace wp {
namespace partitioned_gemm {
template <typename Layout> constexpr int wpm_mm_kind()
{
    // 1: row-major (unit column stride), 2: column-major (unit row stride), 0: other (broadcast/strided views)
    return Layout::Stride::dim(1) == 1 && Layout::Stride::dim(0) >= Layout::Shape::dim(1) ? 1
        : Layout::Stride::dim(0) == 1 && Layout::Stride::dim(1) >= Layout::Shape::dim(0) ? 2 : 0;
}
template <typename Layout> constexpr ulong wpm_mm_ld()
{
    return wpm_mm_kind<Layout>() == 1 ? ulong(Layout::Stride::dim(0)) : ulong(Layout::Stride::dim(1));
}
// load the 8x8 block at (row, col) of a row/column-major tile
template <typename Layout>
inline void wpm_mm_load(thread metal::simdgroup_float8x8& m, const threadgroup float* p, int row, int col)
{
    if (wpm_mm_kind<Layout>() == 1)
        metal::simdgroup_load(m, p, wpm_mm_ld<Layout>(), ulong2(col, row), false);
    else
        metal::simdgroup_load(m, p, wpm_mm_ld<Layout>(), ulong2(row, col), true);
}
template <typename Layout>
inline void wpm_mm_store(thread const metal::simdgroup_float8x8& m, threadgroup float* p, int row, int col)
{
    if (wpm_mm_kind<Layout>() == 1)
        metal::simdgroup_store(m, p, wpm_mm_ld<Layout>(), ulong2(col, row), false);
    else
        metal::simdgroup_store(m, p, wpm_mm_ld<Layout>(), ulong2(row, col), true);
}

// Register block per simdgroup: RU x RV blocks of 8x8 (RU, RV in {1, 2, 4} dividing the block grid). Chosen
// at compile time to minimise the multiply-accumulates on the busiest simdgroup (rounds * RU * RV), then
// the operand loads per k-step ((RU + RV) * rounds).
constexpr int wpm_mm_cost(int BM, int BN, int nsg, int ru, int rv)
{
    if (BM % ru || BN % rv)
        return 1 << 30;
    const int rounds = ((BM / ru) * (BN / rv) + nsg - 1) / nsg;
    return rounds * ru * rv * 64 + rounds * (ru + rv);
}
constexpr int wpm_mm_pick(int BM, int BN, int nsg)  // returns ru * 8 + rv
{
    int best = 9, cost = wpm_mm_cost(BM, BN, nsg, 1, 1);
    for (int ru = 1; ru <= 4; ru *= 2)
        for (int rv = 1; rv <= 4; rv *= 2)
            if (wpm_mm_cost(BM, BN, nsg, ru, rv) < cost) {
                cost = wpm_mm_cost(BM, BN, nsg, ru, rv);
                best = ru * 8 + rv;
            }
    return best;
}

template <bool Accumulate, typename LayoutA, typename LayoutB, typename LayoutC>
inline void wpm_simd_matmul(const threadgroup float* a, const threadgroup float* b, threadgroup float* c, bool read_c)
{
    constexpr int M = LayoutC::Shape::dim(0), N = LayoutC::Shape::dim(1), K = LayoutA::Shape::dim(1);
    constexpr int BM = M / 8, BN = N / 8, NSG = WP_TILE_BLOCK_DIM / 32;
    constexpr int RU = wpm_mm_pick(BM, BN, NSG) / 8, RV = wpm_mm_pick(BM, BN, NSG) % 8;
    constexpr int GN = BN / RV, G = (BM / RU) * GN;
    const int sg = int(__metal_get_simdgroup_index_in_threadgroup(uint()));
    for (int g = sg; g < G; g += NSG) {
        const int bi = (g / GN) * RU, bj = (g % GN) * RV;
        metal::simdgroup_float8x8 acc[RU][RV];
        for (int u = 0; u < RU; ++u)
            for (int v = 0; v < RV; ++v) {
                acc[u][v] = metal::simdgroup_float8x8(0.0f);
                if (read_c)
                    wpm_mm_load<LayoutC>(acc[u][v], c, (bi + u) * 8, (bj + v) * 8);
            }
        for (int k = 0; k < K; k += 8) {
            metal::simdgroup_float8x8 ma[RU], mb[RV];
            for (int u = 0; u < RU; ++u)
                wpm_mm_load<LayoutA>(ma[u], a, (bi + u) * 8, k);
            for (int v = 0; v < RV; ++v)
                wpm_mm_load<LayoutB>(mb[v], b, k, (bj + v) * 8);
            for (int u = 0; u < RU; ++u)
                for (int v = 0; v < RV; ++v)
                    metal::simdgroup_multiply_accumulate(acc[u][v], ma[u], mb[v], acc[u][v]);
        }
        for (int u = 0; u < RU; ++u)
            for (int v = 0; v < RV; ++v)
                wpm_mm_store<LayoutC>(acc[u][v], c, (bi + u) * 8, (bj + v) * 8);
    }
}

template <bool Accumulate, typename LayoutA, typename LayoutB, typename LayoutC,
          typename StorageA, typename StorageB, typename StorageC, typename T>
inline void scalar_matmul(thread const StorageA& A, thread const StorageB& B, thread StorageC& C, thread T& alpha, thread T& beta)
{
    constexpr bool floats = metal::is_same<decltype(A.ptr), threadgroup float*>::value
        && metal::is_same<decltype(B.ptr), threadgroup float*>::value
        && metal::is_same<decltype(C.ptr), threadgroup float*>::value && metal::is_same<T, float>::value;
    constexpr bool shapes = LayoutC::Shape::dim(0) % 8 == 0 && LayoutC::Shape::dim(1) % 8 == 0
        && LayoutA::Shape::dim(1) % 8 == 0;
    constexpr bool layouts = wpm_mm_kind<LayoutA>() != 0 && wpm_mm_kind<LayoutB>() != 0 && wpm_mm_kind<LayoutC>() != 0;
    if constexpr (floats && shapes && layouts && WP_TILE_BLOCK_DIM % 32 == 0) {
        // simdgroup_multiply_accumulate computes C += A*B: alpha must be 1, beta 0 (ignore C) or 1
        if (alpha == T(1) && (!Accumulate || beta == T(0) || beta == T(1))) {
            wpm_simd_matmul<Accumulate, LayoutA, LayoutB, LayoutC>(A.ptr, B.ptr, C.ptr, Accumulate && beta != T(0));
            return;
        }
    }
    scalar_matmul_portable<Accumulate, LayoutA, LayoutB, LayoutC>(A, B, C, alpha, beta);
}
}  // namespace partitioned_gemm
}  // namespace wp
"""

# Register-resident matmul accumulator (static data members: Metal puts them in `constant`). codegen._register_accumulators rewrites a loop whose output tile C
# is only ever the target of tile_matmul_acc(.., A, B, C, 1, 1): C is loaded into simdgroup registers
# before the loop (load), each call multiplies into them (mma), and C is written back after the loop
# (store). Warp's tile_matmul_acc instead reads and writes C in threadgroup memory on every call, with
# two barriers, which costs as much as the multiply when the K-tile is small. Each simdgroup holds the
# same 8x8 blocks wpm_simd_matmul would give it. Shapes or types the fast path can't take leave it inert.
WPM_REG_ACC = r"""
namespace wp {
template <typename X> struct wpm_is_shared { static constexpr constant bool value = false; };
template <typename T, typename L, bool O> struct wpm_is_shared<tile_shared_t<T, L, O>> { static constexpr constant bool value = true; };

template <typename TileA, typename TileB> constexpr bool wpm_acc_ab_ok()
{
    using LA = typename TileA::Layout;
    using LB = typename TileB::Layout;
    return wpm_is_shared<TileA>::value && wpm_is_shared<TileB>::value
        && metal::is_same<typename TileA::Type, float>::value && metal::is_same<typename TileB::Type, float>::value
        && LA::Shape::dim(1) % 8 == 0 && partitioned_gemm::wpm_mm_kind<LA>() != 0 && partitioned_gemm::wpm_mm_kind<LB>() != 0;
}

// TileA0 / TileB0: operands of the loop's first call. If they can't take the fast path, the accumulator is
// inert (no load/store) and every call is Warp's tile_matmul_acc, unchanged.
template <typename TileC, typename TileA0, typename TileB0> struct wpm_acc_t {
    using L = typename TileC::Layout;
    static constexpr constant int M = L::Shape::dim(0), N = L::Shape::dim(1);
    static constexpr constant bool shape_ok = wpm_is_shared<TileC>::value && metal::is_same<typename TileC::Type, float>::value
        && M % 8 == 0 && N % 8 == 0 && partitioned_gemm::wpm_mm_kind<L>() != 0 && WP_TILE_BLOCK_DIM % 32 == 0;
    static constexpr constant int BM = M >= 8 ? M / 8 : 1, BN = N >= 8 ? N / 8 : 1, NSG = WP_TILE_BLOCK_DIM >= 32 ? WP_TILE_BLOCK_DIM / 32 : 1;
    static constexpr constant int RU = partitioned_gemm::wpm_mm_pick(BM, BN, NSG) / 8, RV = partitioned_gemm::wpm_mm_pick(BM, BN, NSG) % 8;
    static constexpr constant int GN = BN / RV, G = (BM / RU) * GN, ROUNDS = (G + NSG - 1) / NSG;
    // at most 16 8x8 fragments (32 floats) per thread, or registers spill
    static constexpr constant bool ok = shape_ok && ROUNDS * RU * RV <= 16 && wpm_acc_ab_ok<TileA0, TileB0>();
    metal::simdgroup_float8x8 acc[ok ? ROUNDS : 1][ok ? RU : 1][ok ? RV : 1];

    inline int group(int r) const { return int(__metal_get_simdgroup_index_in_threadgroup(uint())) + r * NSG; }

    inline void load(thread TileC& C)
    {
        if constexpr (ok) {
            WP_TILE_SYNC();  // C's last writer may be another simdgroup (tile_zeros, a load)
            #pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                const int g = group(r);
                if (G % NSG != 0 && g >= G) continue;  // continue, not break: keeps the loop unrollable
                const int bi = (g / GN) * RU, bj = (g % GN) * RV;
                #pragma unroll
                for (int u = 0; u < RU; ++u)
                    #pragma unroll
                    for (int v = 0; v < RV; ++v)
                        partitioned_gemm::wpm_mm_load<L>(acc[r][u][v], C.data.ptr, (bi + u) * 8, (bj + v) * 8);
            }
        }
    }

    inline void store(thread TileC& C)
    {
        if constexpr (ok) {
            WP_TILE_SYNC();  // nobody may still be reading C (it isn't read in the loop, but be safe at exit)
            #pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                const int g = group(r);
                if (G % NSG != 0 && g >= G) continue;  // continue, not break: keeps the loop unrollable
                const int bi = (g / GN) * RU, bj = (g % GN) * RV;
                #pragma unroll
                for (int u = 0; u < RU; ++u)
                    #pragma unroll
                    for (int v = 0; v < RV; ++v)
                        partitioned_gemm::wpm_mm_store<L>(acc[r][u][v], C.data.ptr, (bi + u) * 8, (bj + v) * 8);
            }
            C.initialized = true;
            WP_TILE_SYNC();
        }
    }

    template <typename Fwd, typename AdjA, typename AdjB, typename TileA, typename TileB, typename Alpha, typename Beta>
    inline void mma(Fwd f, AdjA fa, AdjB fb, thread TileA& A, thread TileB& B, thread TileC& C, thread Alpha& alpha, thread Beta& beta)
    {
        using LA = typename TileA::Layout;
        using LB = typename TileB::Layout;
        constexpr int K = LA::Shape::dim(1);
        if constexpr (ok && wpm_acc_ab_ok<TileA, TileB>()) {
            // A and B were written by tile loads, which end with a barrier; C is private to each simdgroup
            #pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                const int g = group(r);
                if (G % NSG != 0 && g >= G) continue;  // continue, not break: keeps the loop unrollable
                const int bi = (g / GN) * RU, bj = (g % GN) * RV;
                                for (int k = 0; k < K; k += 8) {  // not unrolled: unrolling keeps every k-step's operands live
                    metal::simdgroup_float8x8 ma[RU], mb[RV];
                    #pragma unroll
                    for (int u = 0; u < RU; ++u)
                        partitioned_gemm::wpm_mm_load<LA>(ma[u], A.data.ptr, (bi + u) * 8, k);
                    #pragma unroll
                    for (int v = 0; v < RV; ++v)
                        partitioned_gemm::wpm_mm_load<LB>(mb[v], B.data.ptr, k, (bj + v) * 8);
                    #pragma unroll
                    for (int u = 0; u < RU; ++u)
                        #pragma unroll
                        for (int v = 0; v < RV; ++v)
                            metal::simdgroup_multiply_accumulate(acc[r][u][v], ma[u], mb[v], acc[r][u][v]);
                }
            }
            // the next tile load overwrites A and B: it waits at its own leading barrier (initialized tiles)
        } else if constexpr (ok) {  // a later call whose operands can't: flush, run Warp's, reload
            store(C);
            tile_matmul_acc(f, fa, fb, A, B, C, alpha, beta);
            load(C);
        } else {
            tile_matmul_acc(f, fa, fb, A, B, C, alpha, beta);
        }
    }

};

// Helpers for the per-loop accumulator structs codegen.py writes for "direct" matmul loops (see
// codegen._acc_struct). Their fragments are named members, not an array: Metal's compiler keeps a
// 16-fragment simdgroup_float8x8 array out of registers (about 890 GFLOP/s on an M4) but named values in
// them (about 3,000 GFLOP/s with the same loop).
template <typename V> inline bool wpm_direct_ok(thread const V& g)  // inside the array, rows contiguous
{
    return g.data.strides[1] == int(sizeof(float)) && g.data.strides[0] % int(sizeof(float)) == 0
        && g.offset[0] >= 0 && g.offset[1] >= 0
        && g.offset[0] + V::Shape::dim(0) <= g.data.shape[0] && g.offset[1] + V::Shape::dim(1) <= g.data.shape[1];
}
template <typename V> inline device float* wpm_direct_ptr(thread const V& g)
{
    return (device float*)((device char*)g.data.data
        + int64_t(g.data.strides[0]) * g.offset[0] + int64_t(g.data.strides[1]) * g.offset[1]);
}
template <typename V> inline bool wpm_inside(thread const V& g, int r, int c)
{
    return r >= 0 && c >= 0 && r < g.data.shape[0] && c < g.data.shape[1];
}
template <typename V> inline device float* wpm_elem(thread const V& g, int r, int c)
{
    return (device float*)((device char*)g.data.data + int64_t(g.data.strides[0]) * r + int64_t(g.data.strides[1]) * c);
}
// Edge tiles (partly outside the array, or strided rows): one 8x8 fragment through a 256-byte slot per
// simdgroup, zero-padded like Warp's bounds-checked tile_load / skipped like its tile_store.
template <typename V>
inline void wpm_frag_from_global(thread metal::simdgroup_float8x8& m, thread const V& g, int row, int col, threadgroup float* slot)
{
    const int lane = int(__metal_get_thread_index_in_simdgroup(uint()));
    for (int e = lane; e < 64; e += 32) {
        const int r = g.offset[0] + row + e / 8, c = g.offset[1] + col + e % 8;
        slot[e] = wpm_inside(g, r, c) ? *wpm_elem(g, r, c) : 0.0f;
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::simdgroup_load(m, (const threadgroup float*)slot, 8);
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
}
template <typename V>
inline void wpm_frag_to_global(thread const metal::simdgroup_float8x8& m, thread const V& g, int row, int col, threadgroup float* slot)
{
    const int lane = int(__metal_get_thread_index_in_simdgroup(uint()));
    metal::simdgroup_store(m, slot, 8);
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int e = lane; e < 64; e += 32) {
        const int r = g.offset[0] + row + e / 8, c = g.offset[1] + col + e % 8;
        if (wpm_inside(g, r, c))
            *wpm_elem(g, r, c) = slot[e];
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
}
template <int NSG> inline threadgroup float* wpm_slot_alloc()
{
    return (threadgroup float*)tile_shared_storage_t::alloc(NSG * 64 * int(sizeof(float)))
        + int(__metal_get_simdgroup_index_in_threadgroup(uint())) * 64;
}
template <int NSG> inline void wpm_slot_free()
{
    WP_TILE_SYNC();  // every simdgroup is done with its slot before the space is handed out again
    tile_shared_storage_t::alloc(-NSG * 64 * int(sizeof(float)));
}
}  // namespace wp
"""

# wp::tile_sort for Metal. Warp's CPU sort runs on one lane (serial bitonic, or radix with malloc'd
# scratch); this is a cooperative bitonic network over the shared tiles instead. It uses the variant in
# which every comparator is ascending ("flip" step, then half-cleaners), so the virtual padding up to the
# next power of two behaves as +inf and never moves into range: any length works. Not stable.
TILE_SORT = r"""
namespace wp {
template <typename TileK, typename TileV>
inline void tile_sort(thread TileK& t, thread TileV& t2, int start, int length)
{
    using K = typename TileK::Type;
    using V = typename TileV::Type;
    WP_TILE_SYNC();
    int P = 1;
    while (P < length)
        P <<= 1;
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = WP_TILE_THREAD_IDX; i < (P >> 1); i += WP_TILE_BLOCK_DIM) {
                int a, b;
                if (j == (k >> 1)) {  // flip: position p of each k-block against k-1-p
                    const int p = i % j;
                    a = (i / j) * k + p;
                    b = (i / j) * k + k - 1 - p;
                } else {  // half-cleaner: a against a+j
                    a = (i / j) * 2 * j + (i % j);
                    b = a + j;
                }
                if (b < length) {
                    K ka = t.data(start + a), kb = t.data(start + b);
                    if (kb < ka) {
                        t.data(start + a) = kb;
                        t.data(start + b) = ka;
                        V va = t2.data(start + a);
                        t2.data(start + a) = t2.data(start + b);
                        t2.data(start + b) = va;
                    }
                }
            }
            WP_TILE_SYNC();
        }
    }
}
template <typename TileK, typename TileV> inline void tile_sort(thread TileK& t, thread TileV& t2)
{
    tile_sort(t, t2, 0, int(TileK::Layout::Shape::size()));
}
}  // namespace wp
"""


# Warp's CPU tile path also allocates *temporary* block scratch from the arena at run time (reductions,
# scans, extract, tile_from_thread, FFT/solver staging: up to block_dim x (sizeof(T) + 1) bytes), which
# Warp's static shared-memory accounting does not include because CUDA does those with warp shuffles.
# The arena is threadgroup memory, so over-reserving costs occupancy (Apple GPUs cap it at 32 KB per
# threadgroup): reserve scratch only for kernels that use such ops, sized by their largest tile element.
SCRATCH_OPS = re.compile(r"\bwp::tile_(sum|max|min|argmax|argmin|reduce|scan|extract|from_thread|fft|ifft|cholesky|"
                         r"lower_solve|upper_solve|lu|ldlt|dot|sort)\w*")  # incl. variants: tile_sum_axis, ...
TILE_TYPE = re.compile(r"wp::tile_(?:register|shared)_t<\s*([^,<>]+(?:<[^<>]*>)?)\s*,")
SCALAR_BYTES = {"float32": 4, "float": 4, "int32": 4, "uint32": 4, "int": 4, "bool": 1, "int8": 1, "uint8": 1,
                "int16": 2, "uint16": 2, "int64": 8, "uint64": 8}
SCRATCH_FIXED = 256


def _element_bytes(t: str) -> int:
    t = t.replace("wp::", "").strip()
    m = re.match(r"vec_t<(\d+), (\w+)>", t)
    if m:
        return int(m.group(1)) * SCALAR_BYTES.get(m.group(2), 8)
    m = re.match(r"mat_t<(\d+), (\d+), (\w+)>", t)
    if m:
        return int(m.group(1)) * int(m.group(2)) * SCALAR_BYTES.get(m.group(3), 8)
    m = re.match(r"quat_t<(\w+)>", t)
    if m:
        return 4 * SCALAR_BYTES.get(m.group(1), 8)
    m = re.match(r"transform_t<(\w+)>", t)
    if m:
        return 7 * SCALAR_BYTES.get(m.group(1), 8)
    return SCALAR_BYTES.get(t, 256)  # unknown (structs): be generous


TILE_SHAPE = re.compile(r"tile_shape_t<\s*([\d,\s]+)>")


def scratch_bytes(msl_kernels: str, block_dim: int) -> int:
    """Upper bound on the run-time scratch the generated kernels allocate (0 if they use no such op):
    per-lane partials (value + index + flag, e.g. argmax) and one whole-tile staging buffer (axis
    reductions, FFT and solver staging)."""
    # wpm_acc_t's edge-tile fallback borrows one 8x8 float slot per simdgroup (SLOT_BYTES)
    slots = (block_dim // 32) * 64 * 4 + 16 if ".mma_g(" in msl_kernels or ".store_global(" in msl_kernels else 0
    if not SCRATCH_OPS.search(msl_kernels):
        return slots
    elem = max([_element_bytes(t) for t in TILE_TYPE.findall(msl_kernels)] or [8])
    tile_elems = 1
    for dims in TILE_SHAPE.findall(msl_kernels):
        n = 1
        for d in dims.split(","):
            n *= int(d)
        tile_elems = max(tile_elems, n)
    return block_dim * (elem + 4 + 1) + elem * tile_elems + SCRATCH_FIXED + slots


def arena_bytes(block_dim: int, shared_bytes: int, limit: int | None = None, scratch: int | None = None) -> int:
    """Threadgroup memory a tile launch needs: allocator slots + the kernel's tiles + run-time scratch
    (`scratch` bytes, see scratch_bytes(); None = assume block_dim mat44 partials). Raises if the slots
    and tiles alone exceed `limit`; the scratch headroom is clipped to fit."""
    need = block_dim * ARENA_SLOT_BYTES + int(shared_bytes)
    total = need + (block_dim * 69 + SCRATCH_FIXED if scratch is None else scratch)
    if limit is not None:
        if need > limit:
            raise RuntimeError(f"tile kernel needs {need} bytes of threadgroup memory (block_dim={block_dim}); "
                               f"this GPU allows {limit}")
        total = min(total, limit)
    return max(16, (total + 15) // 16 * 16)


_TILE_HEADER = None
DROPPED: list[tuple[str, str]] = []


def build_tile_header() -> str:
    global _TILE_HEADER
    if _TILE_HEADER is None:
        headers.build_header()  # tile code relies on the core header's state (and its DROP stats)
        seen: set = set()
        text = "\n".join(_inline(f, seen) for f in TILE_FILES)
        stats = headers.collections.Counter()
        before = len(headers.DROPPED)
        body = headers.filter_chunks(text, stats)
        DROPPED[:] = headers.DROPPED[before:]
        del headers.DROPPED[before:]
        body = _pointers_to_threadgroup(body)
        # SIMD_MATMUL is already MSL: splice it in after the conversion passes
        body = body.replace(WPM_SIMD_MATMUL_MARKER, "}  // namespace wp\n" + SIMD_MATMUL + "\nnamespace wp {\n", 1)
        _TILE_HEADER = PRELUDE + body + TILE_SORT + WPM_REG_ACC
    return _TILE_HEADER
