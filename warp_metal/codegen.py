"""Warp's generated CUDA C++ -> Metal Shading Language.

Contract (other modules rely on these signatures):
    cuda_source(kernel) -> str
        The CUDA C++ Warp generates for the kernel's whole module (forward only).
    to_msl(cuda_src, header) -> (msl_src, {kernel_entry_name: [param names in order]})
        Every forward kernel in the module becomes `kernel void <entry>(constant <entry>_params& _p
        [[buffer(0)]], uint _tid [[thread_position_in_grid]])`. <entry>_params has one field per
        CUDA kernel parameter, same order and types, starting with `dim` (launch_bounds_t<N>).
        The host packs exactly that struct (see runtime.launch).
"""

from __future__ import annotations

import re

from warp._src.context import ModuleBuilder

def cuda_source(kernel) -> str:
    mod = kernel.module
    opts = dict(mod.options)
    opts["enable_backward"] = False
    return ModuleBuilder(mod, opts, target="cuda").codegen("cuda")


KERNEL_RE = re.compile(r'extern "C" __global__ void (\w+_cuda_kernel_forward)\(\s*(.*?)\)\s*\{', re.S)
IDX_RE = re.compile(r"const size_t _idx = .*?;")
LOCAL_PTR_RE = re.compile(r"^(\s+)(wp::[^;=]*?)\* (var_\w+);", re.M)


GEN_REF_RE = re.compile(r"^(\s+[\w:<>, ]+?) & (\w+[,)])", re.M)     # generated `T & adj_x,` params
LOOP_START_RE = re.compile(r"^(\s*)start_(\w+):;", re.M)
ASSIGN_THREAD_PTR_RE = re.compile(r"^\s+(var_\w+) = &\(?var_", re.M)


def _rewrite_loops(src: str) -> str:
    """Warp emits loops as labels + goto; Metal forbids both. break/continue always target the innermost loop."""
    names = LOOP_START_RE.findall(src)
    for _, n in names:
        src = re.sub(rf"start_{n}:;", "while (true) {", src)
        src = re.sub(rf"goto start_{n};", "continue;", src)
        src = re.sub(rf"goto end_{n};", "break;", src)
        src = re.sub(rf"end_{n}:;", "}", src)
    return src


def to_msl(src: str, header: str) -> tuple[str, dict[str, list[str]]]:
    """Rewrite Warp's generated CUDA module into MSL. Returns (source, {kernel name: param names})."""
    src = src.replace('#include "builtin.h"', header).replace('#include "deterministic.h"', "")
    kernels = {}

    def kernel_head(m):
        name, params = m.group(1), [p.strip() for p in m.group(2).split(",\n")]
        names = [p.split()[-1] for p in params]
        kernels[name] = names
        struct = f"struct {name}_params {{\n" + "".join(f"    {p};\n" for p in params) + "};\n"
        unpack = "".join(f"    {p} = _p.{n};\n" for p, n in zip(params, names))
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
    src = src[:hdr_end] + "".join(qualify_fn(part) for part in re.split(r"(?m)(?<=^\}\n)", src[hdr_end:]))
    src = GEN_REF_RE.sub(r"\1 thread& \2", src)
    return _rewrite_loops(src), kernels
