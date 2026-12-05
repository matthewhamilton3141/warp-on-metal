"""Warp's generated CUDA C++ -> Metal Shading Language.

Contract (other modules rely on these signatures):
    cuda_source(kernel, block_dim=None) -> str
        The CUDA C++ Warp generates for the kernel's whole module (forward only). block_dim selects
        the module variant (WP_TILE_BLOCK_DIM), which tile kernels depend on.
    to_msl(cuda_src, header) -> (msl_src, {kernel_entry_name: [param names in order]})
        Every forward kernel in the module becomes `kernel void <entry>(constant <entry>_params& _p
        [[buffer(0)]], uint _tid [[thread_position_in_grid]])`. <entry>_params has one field per
        CUDA kernel parameter, same order and types, starting with `dim` (launch_bounds_t<N>).
        The host packs exactly that struct (see runtime.launch).
        Modules that use tiles also get the tile header (tiles.py), and each of their kernels takes
        `threadgroup char* _wp_smem [[threadgroup(0)]]`: the host must set threadgroup memory 0 to
        tiles.arena_bytes(...) for those launches.
"""

from __future__ import annotations

import re
import warnings

from warp._src.context import ModuleBuilder

def cuda_source(kernel, block_dim=None) -> str:
    mod = kernel.module
    opts = dict(mod.options)
    opts["enable_backward"] = False
    # No CUDA arch: tile builtins (tile_matmul, fft, cholesky) skip MathDx LTO and emit Warp's portable code
    opts["output_arch"] = None
    if block_dim is not None:
        opts["block_dim"] = int(block_dim)
    return ModuleBuilder(mod, opts, target="cuda").codegen("cuda")


KERNEL_RE = re.compile(r'extern "C" __global__ void (\w+_cuda_kernel_forward)\(\s*(.*?)\)\s*\{', re.S)
IDX_RE = re.compile(r"const size_t _idx = .*?;")
# local pointer declarations, any element type (wp:: types and generated structs)
LOCAL_PTR_RE = re.compile(r"^(\s+)((?:const )?[A-Za-z_][^;=()]*?)\* (var_\w+);", re.M)
# Metal: every reference needs an address space. Generated helpers (struct constructors, operator+=,
# adjoint stubs) write `T const& x`, `const S& rhs`, `S& operator`; all of them refer to thread values.
GEN_TIGHT_REF_RE = re.compile(r"(?<!thread)(?<!device)(?<!constant)(?<=[\w>])&(?=[\s,)])")
# Generated struct atomics take `S* p`: a pointer into an array, i.e. device memory.
GEN_STRUCT_PTR_RE = re.compile(r"\((\w+)\* p,")


GEN_REF_RE = re.compile(r"^(\s+[\w:<>, ]+?) & (\w+[,)])", re.M)     # generated `T & adj_x,` params
LOOP_START_RE = re.compile(r"^(\s*)start_(\w+):;", re.M)
ASSIGN_THREAD_PTR_RE = re.compile(r"^\s+(var_\w+) = &\(*var_", re.M)  # `&(var_x.f)`, `&((var_p).f)`


def _rewrite_loops(src: str) -> str:
    """Warp emits loops as labels + goto; Metal forbids both. break/continue always target the innermost loop."""
    names = LOOP_START_RE.findall(src)
    for _, n in names:
        src = re.sub(rf"start_{n}:;", "while (true) {", src)
        src = re.sub(rf"goto start_{n};", "continue;", src)
        src = re.sub(rf"goto end_{n};", "break;", src)
        src = re.sub(rf"end_{n}:;", "}", src)
    return src


GEN_STRUCT_RE = re.compile(r"^struct (\w+)\n\{(.*?)^\};", re.M | re.S)
FP64_RE = re.compile(r"\bwp::float64\b")


def _check_fp64(src: str, kernels: dict, params_by_kernel: dict) -> bool:
    """Apple GPUs have no fp64. Locals can run in fp32, but data laid out by the host as 8-byte values
    (kernel parameters, struct fields) cannot be reinterpreted, so those are refused."""
    for name, params in params_by_kernel.items():
        bad = [p for p in params if FP64_RE.search(p)]
        if bad:
            raise NotImplementedError(f"{name}: float64 parameters are not supported on Metal (no fp64): {bad}")
    for sname, body in GEN_STRUCT_RE.findall(src):
        fields = [l.strip() for l in body.splitlines() if l.strip().endswith(";") and "(" not in l]
        bad = [f for f in fields if FP64_RE.search(f)]
        if bad:
            raise NotImplementedError(f"struct {sname}: float64 fields are not supported on Metal (no fp64): {bad}")
    return bool(FP64_RE.search(src))


def to_msl(src: str, header: str) -> tuple[str, dict[str, list[str]]]:
    """Rewrite Warp's generated CUDA module into MSL. Returns (source, {kernel name: param names})."""
    uses_tiles = "wp::tile_" in src
    if uses_tiles:
        from . import tiles
        header = header + tiles.build_tile_header()
    src = src.replace('#include "builtin.h"', header).replace('#include "deterministic.h"', "")
    kernels = {}

    params_by_kernel = {}

    def kernel_head(m):
        name, params = m.group(1), [p.strip() for p in m.group(2).split(",\n")]
        params_by_kernel[name] = params
        names = [p.split()[-1] for p in params]
        kernels[name] = names
        struct = f"struct {name}_params {{\n" + "".join(f"    {p};\n" for p in params) + "};\n"
        unpack = "".join(f"    {p} = _p.{n};\n" for p, n in zip(params, names))
        if uses_tiles:
            # Tile shared memory: the host-sized threadgroup arena helpers reach at threadgroup address 0
            # (see tiles.py). The never-taken store keeps the compiler from dropping the allocation.
            return (f"{struct}\nkernel void {name}(constant {name}_params& _p [[buffer(0)]],\n"
                    f"    threadgroup char* _wp_smem [[threadgroup(0)]],\n"
                    f"    uint _tid [[thread_position_in_grid]])\n{{\n"
                    f"    if (_tid == 0xFFFFFFFFu) _wp_smem[0] = 0;\n{unpack}")
        return (f"{struct}\nkernel void {name}(constant {name}_params& _p [[buffer(0)]],\n"
                f"    uint _tid [[thread_position_in_grid]])\n{{\n{unpack}")

    src = KERNEL_RE.sub(kernel_head, src)
    if not kernels:
        raise ValueError("no forward kernel found in generated source")
    src = IDX_RE.sub("const size_t _idx = _tid;", src)

    # local pointer declarations: element addresses live in device memory, `&local.field` in thread memory
    # (per function: var names repeat across functions)
    def qualify_fn(body: str) -> str:
        thread_ptrs = set(ASSIGN_THREAD_PTR_RE.findall(body))
        body = LOCAL_PTR_RE.sub(lambda m: f"{m.group(1)}{'thread' if m.group(3) in thread_ptrs else 'device'} {m.group(2)}* {m.group(3)};", body)
        for v in thread_ptrs:  # wp::load(T device*) has no thread overload; dereference directly
            body = re.sub(rf"wp::load\({v}\)", f"(*{v})", body)
        return body
    hdr_end = src.index(header) + len(header) if header in src else 0
    head, gen = src[:hdr_end], src[hdr_end:]
    if _check_fp64(gen, kernels, params_by_kernel):
        warnings.warn("Warp code uses float64 locals; Apple GPUs have no fp64, so they are computed in fp32",
                      RuntimeWarning, stacklevel=3)
        gen = "\nnamespace wp { typedef float float64; }  // no fp64 on Apple GPUs: fp64 locals run in fp32\n" + gen
    gen = "".join(qualify_fn(part) for part in re.split(r"(?m)(?<=^\}\n)", gen))
    gen = GEN_REF_RE.sub(r"\1 thread& \2", gen)
    # array_*_slot accessor lambdas always receive array elements: device memory
    gen = gen.replace("[&](auto& _e) -> auto& {", "[&](auto device& _e) -> auto device& {")
    gen = GEN_TIGHT_REF_RE.sub(" thread&", gen)
    gen = GEN_STRUCT_PTR_RE.sub(r"(\1 device* p,", gen)
    return head + _rewrite_loops(gen), kernels
