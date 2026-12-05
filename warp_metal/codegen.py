"""Warp's generated CUDA C++ -> Metal Shading Language.

Contract (other modules rely on these signatures):
    cuda_source(kernel, backward=False, block_dim=None) -> str
        The CUDA C++ Warp generates for this kernel and what it reaches (not the whole module).
        Forward-only unless backward=True, which also emits the `*_cuda_kernel_backward` entries and
        the adj_ functions they call. block_dim selects the module variant (WP_TILE_BLOCK_DIM), which
        tile kernels depend on.
    to_msl(cuda_src, header) -> (msl_src, {kernel_entry_name: [param names in order]})
        Every forward and backward kernel in the module becomes `kernel void <entry>(constant
        <entry>_params& _p [[buffer(0)]], uint _tid [[thread_position_in_grid]])`. <entry>_params has
        one field per CUDA kernel parameter, same order and types, starting with `dim`
        (launch_bounds_t<N>); backward entries continue with one adj_ field per kernel argument.
        The host packs exactly that struct (see runtime.launch).
        Modules that use tiles also get the tile header (tiles.py), and each of their kernels takes
        `threadgroup char* _wp_smem [[threadgroup(0)]]`: the host must set threadgroup memory 0 to
        tiles.arena_bytes(...) for those launches.
"""

from __future__ import annotations

import re
import warnings

from warp._src.context import ModuleBuilder, ModuleHasher

def cuda_source(kernel, backward: bool = False, block_dim=None) -> str:
    """CUDA C++ for just this kernel and the functions/structs it reaches, not its whole module.

    Big modules (Newton's solvers) mix kernels that need features Metal lacks with ones that don't;
    building one kernel at a time keeps an unsupported sibling from breaking the rest, and keeps
    each MSL compile small. Forward-only builds stay lean unless backward=True."""
    mod = kernel.module
    opts = dict(mod.options)
    opts["enable_backward"] = bool(backward)
    # No CUDA arch: tile builtins (tile_matmul, fft, cholesky) skip MathDx LTO and emit Warp's portable code
    opts["output_arch"] = None
    if block_dim is not None:
        opts["block_dim"] = int(block_dim)
    hasher = ModuleHasher([kernel], opts)
    return ModuleBuilder(mod, opts, hasher, target="cuda").codegen("cuda")


KERNEL_RE = re.compile(r'extern "C" __global__ void (\w+_cuda_kernel_(?:forward|backward))\(\s*(.*?)\)\s*\{', re.S)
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


GOTO_LABEL_RE = re.compile(r"goto label(\d+);")
LABEL_RE = re.compile(r"^(\s*)label(\d+):;\s*$")
FORWARD_MARK_RE = re.compile(r"^\s*// forward\s*$")


def _structure_gotos(fn: str) -> str:
    """Remove Warp's `goto labelK` / `labelK:;` pairs from one generated function (Metal forbids goto).

    Warp emits them for `return` in reverse mode: an early return in the forward replay jumps into the
    reverse section, sometimes into an `if (var_c) {` block (whose condition holds at the jump, being
    the same variable that guarded the return) or into a loop body (from within the same iteration).
    All jumps go forward. Structured equivalent with a flag:
      goto labelK;     ->  _wp_goto = K + 1;      (0 means "no jump pending"; Warp numbers labels from 0)
      labelK:;         ->  if (_wp_goto == K + 1) _wp_goto = 0;
      any statement    ->  if (_wp_goto == 0) <statement>   (from the `// forward` section on)
      while (true) {   ->  while (_wp_goto == 0 || _wp_goto == <label inside this loop> ...) {
    so while a jump is pending every statement is skipped, `if` blocks are entered as before, and
    loops are entered or kept running only when the pending label is inside them.
    """
    if not GOTO_LABEL_RE.search(fn):
        return fn
    lines = fn.split("\n")
    start = next((i for i, l in enumerate(lines) if FORWARD_MARK_RE.match(l)), None)
    if start is None:
        raise NotImplementedError("goto in generated code outside a Warp function body")
    first_goto = {}
    for i, l in enumerate(lines):
        for k in GOTO_LABEL_RE.findall(l):
            first_goto.setdefault(k, i)
        m = LABEL_RE.match(l)
        if m and first_goto.get(m.group(2), i) > i:
            raise NotImplementedError(f"backward goto to label{m.group(2)}: only forward jumps are supported")

    # labels inside each `while (true) {` (loops were already rewritten from labels/goto by _rewrite_loops)
    loop_labels: dict[int, set] = {}
    stack = []
    for i in range(start, len(lines)):
        code = lines[i].split("//")[0]
        if code.strip() == "while (true) {":
            stack.append((i, 0)); loop_labels[i] = set()
            continue
        m = LABEL_RE.match(lines[i])
        if m:
            for li, _ in stack:
                loop_labels[li].add(m.group(2))
        if stack:
            depth = stack[-1][1] + code.count("{") - code.count("}")
            if depth < 0:
                stack.pop()
            else:
                stack[-1] = (stack[-1][0], depth)

    out = lines[:start]
    out.append("    int _wp_goto = 0;  // pending forward jump (Metal has no goto)")
    for i in range(start, len(lines)):
        l = lines[i]
        indent = l[: len(l) - len(l.lstrip())]
        st = l.strip()
        m = LABEL_RE.match(l)
        if m:
            out.append(f"{indent}if (_wp_goto == {int(m.group(2)) + 1}) _wp_goto = 0;")
        elif i in loop_labels:
            cond = " || ".join(["_wp_goto == 0"] + [f"_wp_goto == {int(k) + 1}" for k in sorted(loop_labels[i], key=int)])
            out.append(f"{indent}while ({cond}) {{")
        elif st.endswith(";") and not st.startswith("//"):
            st = GOTO_LABEL_RE.sub(lambda g: f"_wp_goto = {int(g.group(1)) + 1};", st)
            out.append(f"{indent}if (_wp_goto == 0) {st}")
        else:
            out.append(l)
    return "\n".join(out)


MATMUL_ACC_RE = re.compile(r"^(\s*)wp::tile_matmul_acc\(([^;()]*)\);\s*$")


def _register_accumulators(fn: str) -> str:
    """Keep a matmul accumulator in simdgroup registers across a loop (see tiles.WPM_REG_ACC).

    Applies to `wp::tile_matmul_acc(f, fa, fb, A, B, C, alpha, beta);` statements in a forward kernel
    when, in the innermost `while (true)` loop around them, C appears only as the C argument of such
    calls, alpha and beta are the constant 1, and the loop has no `return` (the write-back sits after
    the loop, which every `break` reaches). Anything else is left as Warp generated it."""
    if "_cuda_kernel_forward(" not in fn or "wp::tile_matmul_acc(" not in fn or "_wp_goto" in fn:
        return fn
    lines = fn.split("\n")
    spans, open_, depth = [], [], 0
    for i, l in enumerate(lines):
        code = l.split("//")[0]
        if code.strip() == "while (true) {":
            open_.append((i, depth))
        depth += code.count("{") - code.count("}")
        while open_ and open_[-1][0] != i and depth == open_[-1][1]:
            spans.append((open_.pop()[0], i))
    ones = set(re.findall(r"const [\w:]+ (var_\w+) = 1(?:\.0*)?f?;", fn))
    groups: dict[tuple, list[int]] = {}
    for j, l in enumerate(lines):
        m = MATMUL_ACC_RE.match(l)
        if not m:
            continue
        args = [a.strip() for a in m.group(2).split(",")]
        if len(args) != 8 or args[6] not in ones or args[7] not in ones:
            continue
        inner = [s for s in spans if s[0] < j < s[1]]
        if inner:
            span = max(inner)  # innermost: the latest start
            groups.setdefault((span, args[5]), []).append(j)
    edits: dict[int, tuple[str, str]] = {}  # line -> (text before, replacement)
    for ((s, e), c), calls in groups.items():
        body = lines[s + 1:e]
        uses = [k for k, l in enumerate(body, s + 1) if re.search(rf"\b{c}\b", l.split("//")[0])]
        if uses != calls or any(re.search(r"\breturn\b", l.split("//")[0]) for l in body) or s in edits or e in edits:
            continue
        args_ok = all(c not in [a.strip() for a in MATMUL_ACC_RE.match(lines[k]).group(2).split(",")][:5] for k in calls)
        if not args_ok:
            continue
        indent = lines[s][: len(lines[s]) - len(lines[s].lstrip())]
        acc = f"wpm_acc_{c}"
        a0, b0 = [a.strip() for a in MATMUL_ACC_RE.match(lines[calls[0]]).group(2).split(",")][3:5]
        edits[s] = (f"{indent}wp::wpm_acc_t<decltype({c}), decltype({a0}), decltype({b0})> {acc};  // matmul accumulator in registers\n"
                    f"{indent}{acc}.load({c});\n", lines[s])
        edits[e] = ("", f"{lines[e]}\n{indent}{acc}.store({c});")
        for k in calls:
            m = MATMUL_ACC_RE.match(lines[k])
            edits[k] = ("", f"{m.group(1)}{acc}.mma({m.group(2)});")
    if not edits:
        return fn
    return "\n".join(edits[i][0] + edits[i][1] if i in edits else l for i, l in enumerate(lines))


GEN_STRUCT_RE = re.compile(r"^struct (\w+)\n\{(.*?)^\};", re.M | re.S)
UNINIT_LOCAL_RE = re.compile(r"^(\s+)(?!return\b|const\b|static\b)((?:device |thread )?[\w:]+(?:<[^;=(){}]*>)?\s*\**)\s*((?:var|adj)_\w+);$", re.M)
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
    # Warp declares every SSA local up front and a branch may leave it unassigned, e.g. `var_165` set
    # only inside `if (is_box)` yet read by `wp::where(is_box, var_165, ...)`. NVCC tolerates the read;
    # Metal's optimizer treats it as undefined behaviour and has produced kernels that never finish.
    # Zero-initialise every declaration.
    gen = UNINIT_LOCAL_RE.sub(r"\1\2 \3 = {};", gen)
    gen = _rewrite_loops(gen)
    gen = "".join(_structure_gotos(part) for part in re.split(r"(?m)(?<=^\}\n)", gen))
    if "tile_matmul_acc(" in gen:
        gen = "".join(_register_accumulators(part) for part in re.split(r"(?m)(?<=^\}\n)", gen))
    return head + gen, kernels
