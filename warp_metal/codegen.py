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

import os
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
# @wp.kernel(grid_stride=True): a loop striding by the CUDA grid size. On Metal every element gets its own
# thread, so the loop runs once (the increment jumps past the end; `continue` from an early return exits).
GRID_STRIDE_RE = re.compile(r"for \(size_t _idx = [^;]*?threadIdx\.x\);\s*_idx < dim\.size;\s*_idx \+= [^;{]*?gridDim\.x\)\)")
# local pointer declarations, any element type (wp:: types and generated structs)
LOCAL_PTR_RE = re.compile(r"^(\s+)((?:const )?[A-Za-z_][^;=()]*?)\* (var_\w+);", re.M)
# Metal: every reference needs an address space. Generated helpers (struct constructors, operator+=,
# adjoint stubs) write `T const& x`, `const S& rhs`, `S& operator`; all of them refer to thread values.
GEN_TIGHT_REF_RE = re.compile(r"(?<!thread)(?<!device)(?<!constant)(?<=[\w>])&(?=[\s,)])")
# Generated struct atomics take `S* p`: a pointer into an array, i.e. device memory.
GEN_STRUCT_PTR_RE = re.compile(r"\((\w+)\* p,")


GEN_REF_RE = re.compile(r"^(\s+[\w:<>, ]+?) & (\w+[,)])", re.M)     # generated `T & adj_x,` params
LOOP_START_RE = re.compile(r"^(\s*)start_(\w+):;", re.M)
# `&(var_x.f)`, `&((var_p).f)`, and `(wp::uint64*)&(var_a.data)` (an array's .ptr)
ASSIGN_THREAD_PTR_RE = re.compile(r"^\s+(var_\w+) = (?:\([\w:]+\*\))?&\(*var_", re.M)
DERIVED_PTR_RE = re.compile(r"^\s+(var_\w+) = wp::indexref\((var_\w+),", re.M)
CAST_ADDR_OF_LOCAL_RE = re.compile(r"(?<=\s=\s)\(([\w:]+)\*\)&\((?=var_)")
# A generated function's head, `static CUDA_CALLABLE <ret> <name>(\n    <params>)\n{`, and its by-value
# struct parameters (Warp names structs `<Name>_<8 hex>`).
FN_HEAD_RE = re.compile(r"^(static CUDA_CALLABLE [^\n(]*\(\n)(.*?\)\n\{)", re.M | re.S)
STRUCT_PARAM_RE = re.compile(r"^(\s+)([A-Za-z_]\w*_[0-9a-f]{8}) (var_\w+)([,)])", re.M)
MUTATING_CALL = r"\w*(?:inplace|assign|atomic)\w*\("
COMPOUND_ASSIGN = r"\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)"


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


TILE_LOAD_RE = re.compile(r"^(\s*)(var_\w+) = (wp::tile_load<([^;]*?)>\([^;]*\);)\s*$")
TILE_DECL_RE = re.compile(r"^\s*(wp::tile_shared_t<(.*)>) (var_\w+) = wp::tile_alloc_empty<.*\);\s*$")
TILE_ZEROS_RE = re.compile(r"^\s*(var_\w+) = wp::tile_zeros<(?:wp::)?float(?:32)?, (\d+), (\d+)>\(\);\s*$")
TILE_STORE_RE = re.compile(r"^(\s*)wp::tile_store<[^;]*?>\((var_\w+), (var_\w+), (var_\w+), (var_\w+)\);\s*$")
ELIDED_MARK = "// wpm-elided-shared-bytes: "


def _mm_block(bm: int, bn: int, nsg: int) -> tuple[int, int, int]:
    """(RU, RV, rounds) for a direct matmul loop: each simdgroup owns `rounds` blocks of RU x RV 8x8
    fragments of the bm x bn fragment grid, at most 32 fragments in all.

    Measured on an M4 (1024^3 fp32), bigger blocks win even when that leaves simdgroups idle: a 64x64
    tile with 8 simdgroups runs at 1,790 GFLOP/s as 2x4 on all of them and 2,920 as 4x8 on two. Each
    fragment loaded from memory feeds more multiplies, and idle simdgroups cost little since other
    threadgroups fill the core. At equal size, wide beats tall (4x8 2,920 vs 8x4 2,530) and square
    beats thin (4x4 2,840 vs 2x8 2,660). So: blocks no taller than wide first, then the largest, then
    the squarest, then the fewest rounds. WARP_METAL_MM_BLOCK=RUxRV forces a shape (for measurements)."""
    forced = os.environ.get("WARP_METAL_MM_BLOCK")
    cands = []
    for ru in (1, 2, 4, 8):
        for rv in (1, 2, 4, 8):
            if bm % ru or bn % rv:
                continue
            rounds = -(-((bm // ru) * (bn // rv)) // nsg)
            if rounds * ru * rv > 32:
                continue
            if forced and forced != f"{ru}x{rv}":
                continue
            cands.append(((ru <= rv), ru * rv, min(ru, rv), -rounds, ru, rv, rounds))
    if not cands:
        return (0, 0, 0)
    *_, ru, rv, rounds = max(cands)
    return ru, rv, rounds


def _acc_struct(name: str, M: int, N: int, nsg: int, ru: int, rv: int, rounds: int) -> str:
    """MSL for one direct matmul loop's accumulator: ROUNDS x RU x RV named simdgroup_float8x8 members
    and straight-line code over them. Metal's compiler keeps named fragments in registers but not
    arrays of them: a 4x4 block runs at about 3,000 GFLOP/s named and 890 as an array on an M4. (Writing
    the same code inline in the kernel, as plain locals, measured slower: 2,720 vs 2,930.)
    Methods: zero, load/store (C in threadgroup memory), mma_g (operands as Warp's global tile views,
    read straight from device memory), store_global (C straight to the array)."""
    bm, bn = M // 8, N // 8
    gn, G = bn // rv, (bm // ru) * (bn // rv)
    frags = [(r, u, v) for r in range(rounds) for u in range(ru) for v in range(rv)]
    c = lambda r, u, v: f"c{r}_{u}_{v}"

    def per_round(body, ind="        ") -> list[str]:
        out = []
        for r in range(rounds):
            guard = f"if (g < {G}) " if (r + 1) * nsg > G else ""
            out.append(f"{ind}{{ const int g = sg + {r * nsg}; {guard}{{ const int bi = (g / {gn}) * {ru}, bj = (g % {gn}) * {rv};")
            out += [f"{ind}    {l}" for l in body(r)]
            out.append(f"{ind}}} }}")
        return out

    each = lambda fmt: (lambda r: [fmt(c(r, u, v), u, v) for u in range(ru) for v in range(rv)])
    L = [f"struct {name} {{  // {M}x{N} accumulator, {nsg} simdgroups, {rounds} x {ru}x{rv} fragments each",
         "    metal::simdgroup_float8x8 " + ", ".join(c(*f) for f in frags) + ";",
         "    static inline int sgi() { return static_cast<int>(__metal_get_simdgroup_index_in_threadgroup(uint())); }",
         "    inline void zero() {",
         *[f"        {c(*f)} = metal::simdgroup_float8x8(0.0f);" for f in frags],
         "    }",
         "    template <typename TileC> inline void load(thread TileC& C) {",
         "        using L = typename TileC::Layout;",
         "        WP_TILE_SYNC();  // C's last writer may be another simdgroup",
         "        const int sg = sgi();",
         *per_round(each(lambda x, u, v: f"partitioned_gemm::wpm_mm_load<L>({x}, C.data.ptr, (bi + {u}) * 8, (bj + {v}) * 8);")),
         "    }",
         "    template <typename TileC> inline void store(thread TileC& C) {",
         "        using L = typename TileC::Layout;",
         "        WP_TILE_SYNC();",
         "        const int sg = sgi();",
         *per_round(each(lambda x, u, v: f"partitioned_gemm::wpm_mm_store<L>({x}, C.data.ptr, (bi + {u}) * 8, (bj + {v}) * 8);")),
         "        C.initialized = true;",
         "        WP_TILE_SYNC();",
         "    }",
         "    template <typename GA, typename GB> inline void mma_g(thread const GA& ga, thread const GB& gb) {",
         "        constexpr int K = GA::Shape::dim(1);",
         "        static_assert(metal::is_same<typename GA::Type, float>::value && metal::is_same<typename GB::Type, float>::value",
         f"            && GA::Shape::dim(0) == {M} && GB::Shape::dim(1) == {N} && GB::Shape::dim(0) == K && K % 8 == 0,",
         "            \"warp_metal: matmul operands don't match the accumulator codegen wrote\");",
         "        const int sg = sgi();",
         "        if (wpm_direct_ok(ga) && wpm_direct_ok(gb)) {  // the same answer for the whole threadgroup",
         "            const device float* pa = wpm_direct_ptr(ga);",
         "            const device float* pb = wpm_direct_ptr(gb);",
         "            const ulong lda = ulong(ga.data.strides[0]) / sizeof(float), ldb = ulong(gb.data.strides[0]) / sizeof(float);",
         *per_round(lambda r: ["const device float* qa = pa + ulong(bi * 8) * lda;", "const device float* qb = pb + bj * 8;",
                               "for (int k = 0; k < K; k += 8) {",
                               "    metal::simdgroup_float8x8 " + ", ".join([f"a{u}" for u in range(ru)] + [f"b{v}" for v in range(rv)]) + ";",
                               *[f"    metal::simdgroup_load(a{u}, qa, lda, ulong2(k, {u * 8}));" for u in range(ru)],
                               *[f"    metal::simdgroup_load(b{v}, qb, ldb, ulong2({v * 8}, k));" for v in range(rv)],
                               *[f"    metal::simdgroup_multiply_accumulate({c(r, u, v)}, a{u}, b{v}, {c(r, u, v)});"
                                 for u in range(ru) for v in range(rv)],
                               "}"], "            "),
         "            return;",
         "        }",
         f"        threadgroup float* slot = wpm_slot_alloc<{nsg}>();  // edge tile: one fragment at a time",
         *per_round(lambda r: ["for (int k = 0; k < K; k += 8) {", "    metal::simdgroup_float8x8 fa, fb;",
                               *[f"    wpm_frag_from_global(fa, ga, (bi + {u}) * 8, k, slot); wpm_frag_from_global(fb, gb, k, (bj + {v}) * 8, slot); "
                                 f"metal::simdgroup_multiply_accumulate({c(r, u, v)}, fa, fb, {c(r, u, v)});"
                                 for u in range(ru) for v in range(rv)],
                               "}"]),
         f"        wpm_slot_free<{nsg}>();",
         "    }",
         "    template <typename Arr> inline void store_global(thread Arr& arr, int o0, int o1) {",
         f"        const tile_global_t<float, tile_shape_t<{M}, {N}>, true, false> g0(arr, tile_coord(o0, o1));",
         "        const int sg = sgi();",
         "        if (wpm_direct_ok(g0)) {",
         "            device float* p = wpm_direct_ptr(g0);",
         "            const ulong ld = ulong(g0.data.strides[0]) / sizeof(float);",
         *per_round(each(lambda x, u, v: f"metal::simdgroup_store({x}, p, ld, ulong2((bj + {v}) * 8, (bi + {u}) * 8));"), "            "),
         "            return;",
         "        }",
         f"        threadgroup float* slot = wpm_slot_alloc<{nsg}>();",
         *per_round(each(lambda x, u, v: f"wpm_frag_to_global({x}, g0, (bi + {u}) * 8, (bj + {v}) * 8, slot);")),
         f"        wpm_slot_free<{nsg}>();",
         "    }",
         "};"]
    return "namespace wp {\n" + "\n".join(L) + "\n}  // namespace wp\n"


def _tile_decl(lines: list[str], tile: str):
    """(line, type text, dtype, shape, strides) of `tile`'s shared-tile declaration, or None."""
    for i, l in enumerate(lines):
        m = TILE_DECL_RE.match(l)
        if m and m.group(3) == tile:
            ty = m.group(1)
            shape = re.search(r"tile_shape_t<([\d,\s]+)>", ty)
            stride = re.search(r"tile_stride_t<([\d,\s]+)>", ty)
            if not (shape and stride):
                return None
            return (i, ty, ty.split("<", 1)[1].split(",", 1)[0].strip(),
                    tuple(int(x) for x in shape.group(1).split(",")), tuple(int(x) for x in stride.group(1).split(",")))
    return None


def _direct_load(lines: list[str], depths: list[int], loop_start: int, call: int, tile: str) -> int | None:
    """Line of `tile = wp::tile_load<...>(...);` if that load can feed the matmul at `call` directly
    from device memory (wpm_acc_t::mma_g): it sits in the loop, in the same block as the call and before
    it, and nothing else in the function uses `tile` apart from its declaration and that call."""
    load = None
    for i, l in enumerate(lines):
        code = l.split("//")[0]
        if not re.search(rf"\b{tile}\b", code) or i == call:
            continue
        m = TILE_LOAD_RE.match(code)
        if m and m.group(2) == tile and load is None and loop_start < i < call:
            load = i
            continue
        if TILE_DECL_RE.match(code):
            continue
        return None
    if load is None or depths[load] != depths[call] or min(depths[load:call + 1]) < depths[call]:
        return None
    return load


def _uses(lines: list[str], var: str) -> list[int]:
    return [i for i, l in enumerate(lines) if re.search(rf"\b{var}\b", l.split("//")[0])]


def _register_accumulators(fn: str, block_dim: int | None = None, defs: dict | None = None) -> str:
    """Keep a matmul accumulator in simdgroup registers across a loop (see tiles.WPM_REG_ACC).

    Applies to `wp::tile_matmul_acc(f, fa, fb, A, B, C, alpha, beta);` statements in a forward kernel
    when, in the innermost `while (true)` loop around them, C appears only as the C argument of such
    calls, alpha and beta are the constant 1, and the loop has no `return` (the write-back sits after
    the loop, which every `break` reaches). Anything else is left as Warp generated it.

    Two further steps, when the types and shapes are ones the simdgroup path takes (float32, every dim a
    multiple of 8, at most 16 fragments per simdgroup):
      direct  A and B come from tile_loads used by nothing else: they are read straight from device
              memory (mma_g) and their shared tiles are not allocated;
      fused   also C = tile_zeros() before the loop and one tile_store(C) after it, and no other use:
              C is never allocated; zero() and store_global() replace the init and the store.
    The bytes removed are recorded in an ELIDED_MARK comment; runtime subtracts them from the arena."""
    if "_cuda_kernel_forward(" not in fn or "wp::tile_matmul_acc(" not in fn or "_wp_goto" in fn:
        return fn
    defs = {} if defs is None else defs  # generated accumulator structs, by name; the caller emits them
    lines = fn.split("\n")
    spans, open_, depth, depths = [], [], 0, []
    for i, l in enumerate(lines):
        code = l.split("//")[0]
        depths.append(depth)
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
        call_args = [[a.strip() for a in MATMUL_ACC_RE.match(lines[k]).group(2).split(",")] for k in calls]
        if any(c in a[:5] for a in call_args):
            continue
        indent = lines[s][: len(lines[s]) - len(lines[s].lstrip())]
        acc = f"wpm_acc_{c}"
        a0, b0 = call_args[0][3:5]

        # direct: every call's A and B are elidable float32 loads, and C's shape takes the simdgroup path
        cdecl = _tile_decl(lines, c)
        loads = [[_direct_load(lines, depths, s, k, t) for t in a[3:5]] for k, a in zip(calls, call_args)]
        direct = (cdecl is not None and block_dim is not None and block_dim % 32 == 0
                  and all(a[3] != a[4] and None not in ld for a, ld in zip(call_args, loads))
                  and len({x for ld in loads for x in ld}) == 2 * len(calls))
        if direct:
            _, cty, cdt, cshape, cstride = cdecl
            M, N = cshape if len(cshape) == 2 else (0, 0)
            nsg = block_dim // 32
            ru, rv, rounds = _mm_block(M // 8, N // 8, nsg) if M and N and M % 8 == 0 and N % 8 == 0 else (0, 0, 0)
            direct = (cdt == "wp::float32" and M % 8 == 0 and N % 8 == 0 and M and N and ru > 0
                      and cstride in ((N, 1), (1, M)))
            for a, ld in zip(call_args, loads):
                if not direct:
                    break
                ta = TILE_LOAD_RE.match(lines[ld[0]]).group(4).split(",")
                tb = TILE_LOAD_RE.match(lines[ld[1]]).group(4).split(",")
                if len(ta) != 5 or len(tb) != 5 or ta[0].strip() != "wp::float32" or tb[0].strip() != "wp::float32":
                    direct = False
                    break
                (am, ak), (bk, bn) = (int(ta[3]), int(ta[4])), (int(tb[3]), int(tb[4]))
                direct = am == M and bn == N and ak == bk and ak % 8 == 0
        if not direct:
            edits[s] = (f"{indent}wp::wpm_acc_t<decltype({c}), decltype({a0}), decltype({b0})> {acc};  // matmul accumulator in registers\n"
                        f"{indent}{acc}.load({c});\n", lines[s])
            edits[e] = ("", f"{lines[e]}\n{indent}{acc}.store({c});")
            for k in calls:
                m = MATMUL_ACC_RE.match(lines[k])
                edits[k] = ("", f"{m.group(1)}{acc}.mma({m.group(2)});")
            continue

        # fused: C = tile_zeros(...) before the loop, a single tile_store(..., C) after, nothing else
        cuses = _uses(lines, c)
        init = [i for i in cuses if i < s and TILE_ZEROS_RE.match(lines[i]) and TILE_ZEROS_RE.match(lines[i]).group(1) == c]
        store = [i for i in cuses if i > e and TILE_STORE_RE.match(lines[i]) and TILE_STORE_RE.match(lines[i]).group(5) == c]
        fused = (len(init) == 1 and len(store) == 1 and depths[init[0]] == depths[s] == depths[store[0]]
                 and min(depths[init[0]:store[0] + 1]) >= depths[s]
                 and sorted(cuses) == sorted([cdecl[0], init[0], store[0], *calls]))

        elided = set()
        ab_types = {}
        for a, ld in zip(call_args, loads):
            for t, li in zip(a[3:5], ld):
                d = _tile_decl(lines, t)
                ab_types[t] = d[1]
                if d[0] not in edits:
                    edits[d[0]] = ("", f"{indent}// {t}: read straight from device memory (direct matmul operand)")
                    elided.add(t)
                edits[li] = ("", TILE_LOAD_RE.sub(rf"\1auto wpm_g_{t} = \3", lines[li]))
        sname = f"wpm_acc_{M}x{N}_{ru}x{rv}x{rounds}_s{nsg}"
        if sname not in defs:
            defs[sname] = _acc_struct(sname, M, N, nsg, ru, rv, rounds)
        for k, a in zip(calls, call_args):
            edits[k] = ("", f"{MATMUL_ACC_RE.match(lines[k]).group(1)}{acc}.mma_g(wpm_g_{a[3]}, wpm_g_{a[4]});")
        head = f"{indent}wp::{sname} {acc};  // matmul accumulator in registers ({rounds} x {ru}x{rv} fragments per simdgroup)\n"
        if fused:
            edits[cdecl[0]] = ("", f"{indent}// {c}: kept in simdgroup registers, never in threadgroup memory")
            edits[init[0]] = ("", f"{indent}// {c} = 0: {acc}.zero() below")
            m = TILE_STORE_RE.match(lines[store[0]])
            edits[store[0]] = ("", f"{m.group(1)}{acc}.store_global({m.group(2)}, {m.group(3)}, {m.group(4)});")
            elided.add(c)
            edits[s] = (head + f"{indent}{acc}.zero();\n", lines[s])
        else:
            edits[s] = (head + f"{indent}{acc}.load({c});\n", lines[s])
            edits[e] = ("", f"{lines[e]}\n{indent}{acc}.store({c});")
        nbytes = 0
        for t in elided:
            shape = _tile_decl(lines, t)[3]
            n = 4
            for d in shape:
                n *= d
            nbytes += (n + 15) // 16 * 16
        edits[s] = (f"{indent}{ELIDED_MARK}{nbytes}\n" + edits[s][0], edits[s][1])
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



# ---------------------------------------------------------------- in-kernel wp.zeros / wp.empty
# Warp 1.20 lets kernels and functions make small arrays (`wp.zeros(shape=(10,), dtype=wp.vec2)`), held
# in a stack buffer: wp::fixedarray_t<Size, T>, an array_t whose data points at its own storage. Code
# then uses it as any array: passes it to functions taking array_t, and even re-wraps its `.ptr` plus an
# offset as another array (Newton's polygon clipper). CUDA's generic pointers allow that; Metal's
# array_t holds a device pointer, which can't address thread memory. So each thread gets a slice of a
# device scratch buffer and every fixed array is an ordinary array_t into it. Functions take the next
# free scratch address as a hidden by-value first parameter: a callee's arrays are released on return.
FIXED_MARK = "// wpm-fixed-bytes-per-thread: "
FIXED_DECL_RE = re.compile(r"wp::fixedarray_t<(\d+), (.+?)>\s+((?:var|adj)_\w+)\s*(?:\{wp::no_init_t\{\}\}|=\s*\{\}|\{\})?;")
FIXED_INIT_RE = re.compile(r"^(\s+)((?:var|adj)_\w+) = wp::fixedarray_(zeros|empty)<(\d+), (.+?)>\((.*?)\);$", re.M)
FIXED_PARAM_RE = re.compile(r"wp::fixedarray_t<(\d+), (.+?)>(\s*&)?\s+((?:var|adj)_\w+)(?=[,)])")
FN_DEF_RE = re.compile(r"^((?:static|inline|WP_NOINLINE) )*CUDA_CALLABLE [^\n;{]*?\b(\w+)\(", re.M)
USER_FN_RE = re.compile(r"\w+_\d+")  # Warp's @wp.func overloads: name_0, adj_name_0 (struct helpers have no index)
_SCALAR_BYTES = {"bool": 1, "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "float16": 2, "int32": 4, "uint32": 4,
                 "float32": 4, "int64": 8, "uint64": 8, "float64": 8}
_SCALAR_T = r"wp::(?:" + "|".join(_SCALAR_BYTES) + r")"


def _type_bytes(t: str) -> int:
    """Byte size of a Warp C++ value type, as Warp's codegen spells it. Raises for anything else."""
    t = t.strip()
    m = re.fullmatch(_SCALAR_T, t)
    if m:
        return _SCALAR_BYTES[t[4:]]
    for pat, count in ((r"wp::vec_t<(\d+), (.+)>", lambda g: int(g[0])),
                       (r"wp::mat_t<(\d+), (\d+), (.+)>", lambda g: int(g[0]) * int(g[1])),
                       (r"wp::quat_t<(.+)>", lambda g: 4), (r"wp::transform_t<(.+)>", lambda g: 7)):
        m = re.fullmatch(pat, t)
        if m:
            return count(m.groups()) * _type_bytes(m.groups()[-1])
    raise NotImplementedError(f"in-kernel array of {t}: element type not supported on Metal")


def _fixed_arrays(gen: str) -> tuple[str, int]:
    """Rewrite fixedarray_t locals to scratch-backed array_t (see FIXED_MARK). Returns (code, bytes each
    thread needs): the sum over every function, a bound on any call chain since Warp has no recursion."""
    total = 0

    def decl(m):
        nonlocal total
        size, t, name = int(m.group(1)), m.group(2), m.group(3)
        est = (size * _type_bytes(t) + 15) & ~15
        total += est
        return f"wp::array_t<{t}> {name} = wp::wpm_fixed<{t}, {size}, {est}>(wpm_fx);"

    gen = FIXED_DECL_RE.sub(decl, gen)

    # A fixedarray parameter: Warp's generated copy keeps the data pointer, so the callee's writes reach
    # the caller's array (Warp's CPU backend behaves so). An array_t into the caller's scratch does the same.
    gen = FIXED_PARAM_RE.sub(lambda m: f"wp::array_t<{m.group(2)}>{m.group(3) or ''} {m.group(4)}", gen)
    gen = FIXED_INIT_RE.sub(lambda m: f"{m.group(1)}wp::wpm_fixed_shape<{m.group(4)}, {'true' if m.group(3) == 'zeros' else 'false'}>"
                                      f"({m.group(2)}, {m.group(6)});", gen)
    if "fixedarray_t<" in gen:
        raise NotImplementedError("fixedarray used as a parameter, return value or struct field: not supported on Metal")
    names = {m.group(2) for m in FN_DEF_RE.finditer(gen) if USER_FN_RE.fullmatch(m.group(2))}
    if names:
        pat = re.compile(r"(?<![\w:.>])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\(")
        out = []
        for line in gen.splitlines(keepends=True):
            if FN_DEF_RE.match(line):
                line = pat.sub(r"\1(device uchar* wpm_fx, ", line, count=1)
            else:
                line = pat.sub(r"\1(wpm_fx, ", line)
            out.append(line)
        gen = "".join(out)
        gen = re.sub(r"\((device uchar\* )?wpm_fx, (\s*)\)", lambda m: f"({m.group(1) or ''}wpm_fx{m.group(2)})", gen)
    return gen, total


FIXED_HELPERS = """
namespace wp {
template <typename T, int Size, int Bytes>
inline array_t<T> wpm_fixed(device uchar* thread& fx) {
    static_assert(sizeof(T) * Size <= Bytes, "warp_metal: fixedarray element size estimate is too small");
    array_t<T> a = array_t<T>((device T*)fx, Size);
    fx += Bytes;
    return a;
}
template <int Size, bool Zero, typename T>
inline void wpm_fixed_shape(thread array_t<T>& a, int d0, int d1 = 0, int d2 = 0, int d3 = 0) {
    device T* p = a.data;
    if (d1 == 0) a = array_t<T>(p, d0);
    else if (d2 == 0) a = array_t<T>(p, d0, d1);
    else if (d3 == 0) a = array_t<T>(p, d0, d1, d2);
    else a = array_t<T>(p, d0, d1, d2, d3);
    if (Zero) for (int i = 0; i < Size; ++i) p[i] = T();
}
}  // namespace wp
"""


def _may_write(body: str, var: str) -> bool:
    """Could this function body change the struct parameter `var`? Conservative: unsure means yes."""
    body = re.sub(r"//[^\n]*", "", body)  # Warp echoes the Python source in comments
    body = re.sub(r"\b(var_\w+)->", r"(*\1).", body)
    use = rf"(?<![\w.]){var}\b"
    if re.search(rf"{use}(?:\s*\.\s*\w+|\[[^\]]*\])*{COMPOUND_ASSIGN}", body):  # var = .., var.f += ..
        return True
    if re.search(rf"{MUTATING_CALL}[^;\n]*{use}", body):  # wp::assign_inplace(var.f, ..), atomics
        return True
    if re.search(rf"&\s*\(*\s*{var}\b(?!\s*\)*\s*\.)", body):  # address of the whole struct
        return True
    # Warp reads a field through a pointer, `var_0 = &((var).f); ... (*var_0)`: follow every such
    # pointer (and pointers into what it points at) and allow only reads through it.
    ptrs, todo = set(), [var]
    while todo:
        src = todo.pop()
        base = rf"\(*\s*{src}\s*\)*" if src == var else rf"\(*\s*\*\s*{src}\s*\)*"
        for p in re.findall(rf"^\s+(var_\w+) = (?:\([^()]*\))?&\(*{base}\s*\.", body, re.M):
            if p not in ptrs:
                ptrs.add(p)
                todo.append(p)
    for p in ptrs:
        rest = re.sub(rf"^\s+(?:[^;\n]*\*\s*)?{p}(?: = \{{\}})?;$", "", body, flags=re.M)  # its declaration
        rest = re.sub(rf"^\s+{p} = [^;]*;$", "", rest, flags=re.M)  # its definition
        if re.search(rf"(?<!\*){p}\b", rest.replace(f"(*{p})", "")):  # used other than as (*p)
            return True
        if re.search(rf"\(\*{p}\)(?:\s*\.\s*\w+|\[[^\]]*\])*{COMPOUND_ASSIGN}", rest):
            return True
        if re.search(rf"{MUTATING_CALL}[^;\n]*\(\*{p}\)", rest):
            return True
    return False


def _struct_params_by_ref(fn: str) -> str:
    """Pass a function's struct parameters by reference (`T thread&`) when the function never writes to them.

    Warp passes structs to functions by value and reads their fields through pointers (`&((var).f)`).
    Apple's compiler then keeps each copy in addressable memory: Newton's ContactWriterData (21 arrays,
    about 1.2 KB) passed through two writer calls made its narrow-phase kernel spill about 2.5 KB per
    thread and run at the 192-register ceiling. A reference to the caller's value avoids the copies; a
    function that writes to its copy keeps the by-value parameter."""
    m = FN_HEAD_RE.search(fn)
    if not m:
        return fn
    params, body = m.group(2), fn[m.end():]

    def by_ref(p):
        if _may_write(body, p.group(3)):
            return p.group(0)
        return f"{p.group(1)}{p.group(2)}& {p.group(3)}{p.group(4)}"  # `thread` added with other refs below

    new_params = STRUCT_PARAM_RE.sub(by_ref, params)
    return fn if new_params == params else fn[:m.start(2)] + new_params + fn[m.end(2):]


def to_msl(src: str, header: str, struct_refs: bool = True) -> tuple[str, dict[str, list[str]]]:
    """Rewrite Warp's generated CUDA module into MSL. Returns (source, {kernel name: param names})."""
    uses_tiles = "wp::tile_" in src
    uses_fixed = "wp::fixedarray_t<" in src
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
        if uses_fixed:  # this thread's slice of the scratch buffer (host binds it at buffer 1)
            unpack = ("    device uchar* wpm_fx = _wpm_fx + ulong(_tid) * WPM_FX_BYTES;\n" + unpack)
            params_fx = "    device uchar* _wpm_fx [[buffer(1)]],\n"
        else:
            params_fx = ""
        if uses_tiles:
            # Tile shared memory: the host-sized threadgroup arena helpers reach at threadgroup address 0
            # (see tiles.py). The never-taken store keeps the compiler from dropping the allocation.
            return (f"{struct}\nkernel void {name}(constant {name}_params& _p [[buffer(0)]],\n{params_fx}"
                    f"    threadgroup char* _wp_smem [[threadgroup(0)]],\n"
                    f"    uint _tid [[thread_position_in_grid]])\n{{\n"
                    f"    if (_tid == 0xFFFFFFFFu) _wp_smem[0] = 0;\n{unpack}")
        return (f"{struct}\nkernel void {name}(constant {name}_params& _p [[buffer(0)]],\n{params_fx}"
                f"    uint _tid [[thread_position_in_grid]])\n{{\n{unpack}")

    src = KERNEL_RE.sub(kernel_head, src)
    if not kernels:
        raise ValueError("no forward kernel found in generated source")
    src = IDX_RE.sub("const size_t _idx = _tid;", src)
    src = GRID_STRIDE_RE.sub("for (size_t _idx = _tid; _idx < dim.size; _idx = dim.size)", src)

    # local pointer declarations: element addresses live in device memory, `&local.field` in thread memory
    # (per function: var names repeat across functions)
    def qualify_fn(body: str) -> str:
        thread_ptrs = set(ASSIGN_THREAD_PTR_RE.findall(body))
        while True:  # an element pointer into a thread value is a thread pointer: `p2 = wp::indexref(p1, i)`
            more = {a for a, b in DERIVED_PTR_RE.findall(body) if b in thread_ptrs} - thread_ptrs
            if not more:
                break
            thread_ptrs |= more
        body = CAST_ADDR_OF_LOCAL_RE.sub(r"(thread \1*)&(", body)
        body = LOCAL_PTR_RE.sub(lambda m: f"{m.group(1)}{'thread' if m.group(3) in thread_ptrs else 'device'} {m.group(2)}* {m.group(3)};", body)
        for v in thread_ptrs:  # wp::load/store(T device*) have no thread overloads; dereference directly
            body = re.sub(rf"wp::load\({v}\)", f"(*{v})", body)
            body = re.sub(rf"^(\s+)wp::store\({v}, (var_\w+)\);$", rf"\1(*{v}) = \2;", body, flags=re.M)
        return body
    hdr_end = src.index(header) + len(header) if header in src else 0
    head, gen = src[:hdr_end], src[hdr_end:]
    if _check_fp64(gen, kernels, params_by_kernel):
        warnings.warn("Warp code uses float64 locals; Apple GPUs have no fp64, so they are computed in fp32",
                      RuntimeWarning, stacklevel=3)
        gen = "\nnamespace wp { typedef float float64; }  // no fp64 on Apple GPUs: fp64 locals run in fp32\n" + gen
    if uses_fixed:
        gen, fx_bytes = _fixed_arrays(gen)
        gen = (f"{FIXED_MARK}{fx_bytes}\nconstant constexpr ulong WPM_FX_BYTES = {fx_bytes};\n"
               + FIXED_HELPERS + gen)
    gen = "".join(qualify_fn(part) for part in re.split(r"(?m)(?<=^\}\n)", gen))
    if struct_refs:
        gen = "".join(_struct_params_by_ref(part) for part in re.split(r"(?m)(?<=^\}\n)", gen))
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
        bd = re.search(r"#define WP_TILE_BLOCK_DIM (\d+)", src)
        defs: dict[str, str] = {}
        parts = []
        for part in re.split(r"(?m)(?<=^\}\n)", gen):
            before = set(defs)
            part = _register_accumulators(part, int(bd.group(1)) if bd else None, defs)
            parts.append("".join(defs[k] for k in defs if k not in before) + part)  # each struct before its first use
        gen = "".join(parts)
    return head + gen, kernels
