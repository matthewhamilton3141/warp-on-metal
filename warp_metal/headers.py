"""Mechanically convert Warp's native headers to MSL and count what the Metal compiler rejects.

Contract: build_header() -> str  (MSL source of Warp's native headers, cached per process)
Run `python -m warp_metal.headers` to compile the header alone and print grouped errors.

Rules: references and pointers written in Warp's clang-format style (`T& x`, `T* x`) get an
explicit address space: references -> thread, pointers -> device. Includes are inlined; headers
outside the math core are skipped for now.
"""
import collections, pathlib, re, sys
import warp

NATIVE = pathlib.Path(warp.__file__).parent / "native"
# headers whose pointers/casts refer to thread-local values (only their atomics touch device memory)
MATH_HEADERS = ("vec.h", "mat.h", "quat.h", "spatial.h", "intersect.h", "intersect_tri.h", "svd.h", "solid_angle.h")
CORE = ["crt.h", "builtin.h", "initializer_array.h", "vec.h", "mat.h", "quat.h", "spatial.h", "intersect.h", "intersect_tri.h", "array.h", "tuple.h", "range.h", "rand.h", "noise.h", "svd.h", "hashgrid.h", "bvh.h", "mesh.h", "solid_angle.h"]
seen = set()

REF = re.compile(r"(?<!device)(?<=[\w>\]])&(?=[\s)>,])")       # T& x  -> T thread& x
PTR = re.compile(r"(?<=[\w>\]])\*(?=[\s)>,])")      # T* x  -> T device* x

CONST_REF = re.compile(r"(\bconst\s+[\w:]+(?:<[^;(){}]*?>)?) thread&\s*(?=\w)")
# array.h: a non-const T& is an array element in device memory, except adjoint outputs (`T& adj_value`,
# `T& adj_compare`), which are the caller's thread-local accumulators.
ELEMENT_REF = re.compile(r"(?<!const )(?<![\w:])(T|Type)&(?=[\s)>,])(?!\s*adj_)")

def qualify(line: str, name: str = "") -> str:
    code, sep, comment = line.partition("//")
    if name in ("vec.h", "mat.h", "quat.h", "spatial.h"):
        code = re.sub(r"\bhalf\b(?!\s*>)", "half_", code)  # local variable named half; `half` is a Metal type
    if name == "array.h":
        # Metal has no inheritance: recurse through a member typedef instead of a base class
        code = code.replace(
            "struct make_index_sequence_impl : make_index_sequence_impl<N - 1, N - 1, Is...> { };",
            "struct make_index_sequence_impl { using type = typename make_index_sequence_impl<N - 1, N - 1, Is...>::type; };")
        code = code.replace("const slice_t (&slices)", "const slice_t thread (&slices)")  # reference-to-array param
        code = ELEMENT_REF.sub(r"\1 device&", code)
    code = REF.sub(" thread&", code)
    # `const T&` becomes `const T` (params, locals, return types). A device lvalue (mesh.points[i],
    # node->bounds) can't bind to a `thread&` in Metal, while a by-value const binds from any address
    # space; Metal inlines everything, so the copy is free.
    # ...except accessors that return a const reference (`const vec& v_vec(const spatial_vector&)`): they
    # come paired with a non-const overload, and a by-value parameter would make the pair ambiguous.
    # ...and copy constructors (`tile_shared_t(const tile_shared_t& other)`), which C++ requires by reference.
    # Not in tile headers: they pass tiles by const ref on purpose (copying an owning shared tile is a
    # static_assert, and by-value overloads of to_tile() become ambiguous).
    if not name.startswith("tile") and not re.search(r"\bconst [\w:<>, ]+ thread& \w+\(|\b(\w+)\s*\(const \1 thread&", code):
        code = CONST_REF.sub(r"\1 ", code)
    code = re.sub(r"(?<=[\w>])(&&?)\.\.\.", r" thread\1...", code)  # parameter packs: T&... / T&&...
    code = PTR.sub(" __WPM_AS__*" if name in MATH_HEADERS else " device*", code)
    if name in MATH_HEADERS:  # `T& x = *ptr;` refers to whatever the pointer does
        code = re.sub(r"(\w+) thread& (\w+) = \*(\w+);", r"\1 __WPM_AS__& \2 = *\3;", code)
    if name == "tuple.h":  # forwarding references to the per-element callable (a thread lambda)
        code = code.replace("Callable&&", "Callable thread&&")
    if name == "bvh.h":
        # bvh_stack_t is the CUDA shared-memory traversal stack (BVH_SHARED_STACK is 0 off CUDA, where
        # queries use a local int stack[]); it only has to compile, so point it at thread memory
        code = code.replace("int device* ptr;", "int thread* ptr;")
    # wp::str holds string literals, which Metal places in the constant address space
    code = code.replace("typedef const char device* str;", "typedef const constant char* str;")
    if name == "svd.h":
        # svd.h spells references/pointers `Type &x` / `Type * x` (other ` * ` are multiplications)
        code = re.sub(r"\bType &(?=\w)", "Type thread& ", code)
        code = re.sub(r"\bType \* (?=\w)", "Type thread* ", code)
    code = re.sub(r"^static constexpr ", "constant constexpr ", code)
    code = re.sub(r"^(\s+)static constexpr (?!constant)(?=[\w:<>, ]+ \w+\s*=)", r"\1static constexpr constant ", code)
    code = re.sub(r"^(const|constexpr) (?=[\w:]+ \w+\s*=)", r"constant \1 ", code)
    code = code.replace("operator T*()", "operator device T*()")
    code = code.replace("1LL", "1L").replace("unsigned long long", "ulong").replace("long long", "long")
    code = re.sub(r"(?<![\w>])::(\w+)\s*\(", r"metal::\1(", code)
    code = re.sub(r"metal::(\w+?)f\(", lambda m: f"{LIBM_MAP.get(m.group(1), 'metal::' + m.group(1) + 'f')}(", code)
    code = re.sub(r"metal::(erf|erfc|erfinv|erfcinv|fabs)\(", lambda m: LIBM_MAP[m.group(1)] + "(", code)
    code = re.sub(r"^static const (?=\w+ \w+ =)", "constant ", code)
    return code + sep + comment

# Dropped wherever they appear in code (comments are stripped first): types and constructs Metal lacks.
# goto: Metal forbids it. Adjoints pasted from Warp's codegen (`goto labelK` for early returns) are
# rewritten structurally first (see filter_chunks); anything still using goto after that is dropped.
DROP = re.compile(r"\bgoto\b|\bhalf\b|float16|bfloat16|__device__|asm\s*\(|__nv_|__half|llabs|fixedarray_t|print\(u?long \w+(, u?long \w+)?\)")
# fp64: Apple GPUs have none. A declaration whose *signature* uses it is dropped (its float overload
# remains); fp64 *locals* inside a body (e.g. the 4x4 inverse's accumulators) are rewritten to float.
FP64 = re.compile(r"\bdouble\b|\bfloat64\b|\b(?:vec[234]|mat(?:22|33|44)|quat|transform|spatial_vector|spatial_matrix)d\b")
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
GOTO_LABEL = re.compile(r"\bgoto label\d+;")

def chunks(text: str):
    """Split C++ into top-level declarations by brace depth (good enough for Warp's style)."""
    buf, depth = [], 0
    for line in text.splitlines():
        st = line.strip()
        if depth == 0 and re.match(r"^[A-Z_0-9]+\(\w+\)\s*;?\s*(//.*)?$", st):  # DECLARE_X_OPS(T) invocation
            if buf: yield "\n".join(buf); buf = []
            yield line; continue
        if depth == 0 and (re.match(r"(extern \"C\"\s*\{|namespace\s+\w+\s*\{)\s*(//.*)?$", st) or re.match(r"\}\s*//\s*(namespace|extern)", st) or st == "} // namespace wp"):
            if buf: yield "\n".join(buf); buf = []
            yield line; continue
        buf.append(line)
        code = line.split("//")[0]
        depth += code.count("{") - code.count("}")
        if depth <= 0 and (code.rstrip().endswith(("}", ";", "}}")) or line.startswith("#") or not code.strip()):
            yield "\n".join(buf); buf, depth = [], 0
    if buf: yield "\n".join(buf)

# Math headers (vec/mat/quat/...) take pointers both to locals (thread) and to array elements (device,
# e.g. indexref(&arr[i], j), atomics). Metal can't template over address spaces, so a function whose
# *parameters* include a pointer is emitted twice, once per space, and overload resolution picks. Pointers
# that only appear in return types, locals or casts refer to thread values.
PTR_PARAM = re.compile(r"[\w>\]]\s*__WPM_AS__\*\s*\w+\s*[,)=]")
TYPE_DECL = re.compile(r"\b(struct|class|union)\s+\w+\s*(:|\{|$)|^\s*(using|typedef)\b", re.M)


def resolve_address_spaces(chunk: str, code: str) -> str:
    sig = code.split("{", 1)[0]
    if PTR_PARAM.search(sig) and not TYPE_DECL.search(sig):
        return chunk.replace("__WPM_AS__", "thread") + "\n" + chunk.replace("__WPM_AS__", "device")
    return chunk.replace("__WPM_AS__", "thread")


DECL_NAME = re.compile(r"([A-Za-z_]\w*)\s*\(")
KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "static_assert", "decltype", "alignas", "defined"}


def _decl_name(code: str) -> str | None:
    sig = code.split("{", 1)[0]
    for m in DECL_NAME.finditer(sig):
        if m.group(1) not in KEYWORDS and not m.group(1).isupper():
            return m.group(1)
    return None


def _drop_dangling(kept: list[tuple[str, str]], dropped_names: set[str], stats) -> list[str]:
    """Drop kept declarations that call a function none of whose definitions survived (e.g. a
    hand-written adjoint with goto), repeating until nothing changes. Template bodies would only
    fail on instantiation, but they are dropped too so the header stays self-consistent."""
    while True:
        defined = {_decl_name(code) for _, code in kept}
        # adjoint helpers are overloaded per arity, so one dropped overload already leaves callers dangling
        missing = (dropped_names - defined) | {n for n in dropped_names if n and n.startswith("adj_")}
        if not missing:
            break
        pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, missing))) + r")\s*\(")
        nxt, changed = [], False
        for c, code in kept:
            m = pat.search(code) if code else None
            if m and (_decl_name(code) != m.group(1) or m.group(1).startswith("adj_")) and code.count(m.group(1)) > 1 - (_decl_name(code) != m.group(1)):
                stats["dropped"] += 1
                DROPPED.append((f"calls dropped {m.group(1)}", c.strip().splitlines()[0][:160]))
                dropped_names.add(_decl_name(code))
                changed = True
                continue
            nxt.append((c, code))
        kept = nxt
        if not changed:
            break
    return [c for c, _ in kept]


def filter_chunks(text: str, stats) -> str:
    out = []
    dropped_names: set[str] = set()
    for c in chunks(text):
        if c.lstrip().startswith("#") or re.match(r"\s*(namespace\s+\w+\s*\{|\}\s*//)", c):
            out.append((c, "")); continue
        code = COMMENT.sub("", c)
        if GOTO_LABEL.search(code):  # e.g. adj_closest_point_to_triangle (intersect.h), generated-code layout
            from .codegen import _structure_gotos
            try:
                c = _structure_gotos(c)
                code = COMMENT.sub("", c)
            except NotImplementedError:
                pass  # left with goto: dropped below
        m = DROP.search(code)
        if not m and FP64.search(code.split("{", 1)[0]):
            m = FP64.search(code.split("{", 1)[0])
        if not m and FP64.search(code):
            c = re.sub(r"\bdouble\b", "float", c)
            c = re.sub(r"\bfloat64\b", "float32", c)
        if not m and "__WPM_AS__" in c:
            c = resolve_address_spaces(c, code)
        if m:
            stats["dropped"] += 1
            sig = next((l.strip() for l in c.splitlines() if l.strip() and not l.strip().startswith("//")), "")
            DROPPED.append((m.group(0), sig[:160]))
            name = _decl_name(code)
            if name:
                dropped_names.add(name)
            continue
        out.append((c, COMMENT.sub("", c)))
    return "\n".join(_drop_dangling(out, dropped_names, stats)).replace("__WPM_AS__", "thread")  # e.g. inside macros

def inline(name: str) -> str:
    if name in seen:
        return ""
    seen.add(name)
    out = []
    for line in (NATIVE / name).read_text().splitlines():
        m = re.match(r'\s*#include\s+[<"]([^">]+)[">]', line)
        if m:
            inc = m.group(1)
            if name == "builtin.h" and inc == "vec.h":  # after Warp's scalar atomics, before vector ones
                out.append((pathlib.Path(__file__).parent / "metal_atomics.h").read_text())
            out.append(inline(inc) if inc in CORE else f"// skipped include {inc}")
            continue
        if line.strip() == "#pragma once":
            continue
        out.append(qualify(line, name))
    return "\n".join(out)

STATS = collections.Counter()
DROPPED: list[tuple[str, str]] = []  # (matched pattern, first line of the dropped declaration)

LIBM = "sqrt cbrt exp exp2 log log2 log10 pow sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil round rint trunc fmod fmin fmax copysign".split()
LIBM_MAP = {f: "metal::" + f for f in LIBM}
LIBM_MAP.update(cbrt="mtl_cbrt", fabs="metal::abs", erf="mtl_erf", erfc="mtl_erfc", erfinv="mtl_erfinv", erfcinv="mtl_erfcinv")
ERF = """
// Metal has no erf family. A&S 7.1.26-style erf (|err| < 1.5e-7) and Giles' erfinv.
inline float mtl_erf(float x) {
    float s = metal::sign(x), a = metal::abs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * metal::exp(-a * a);
    return s * y;
}
inline float mtl_erfc(float x) { return 1.0f - mtl_erf(x); }
inline float mtl_erfinv(float x) {
    float w = -metal::log((1.0f - x) * (1.0f + x)), p;
    if (w < 5.0f) { w -= 2.5f; p = 2.81022636e-08f; p = 3.43273939e-07f + p*w; p = -3.5233877e-06f + p*w; p = -4.39150654e-06f + p*w;
        p = 0.00021858087f + p*w; p = -0.00125372503f + p*w; p = -0.00417768164f + p*w; p = 0.246640727f + p*w; p = 1.50140941f + p*w; }
    else { w = metal::sqrt(w) - 3.0f; p = -0.000200214257f; p = 0.000100950558f + p*w; p = 0.00134934322f + p*w; p = -0.00367342844f + p*w;
        p = 0.00573950773f + p*w; p = -0.0076224613f + p*w; p = 0.00943887047f + p*w; p = 1.00167406f + p*w; p = 2.83297682f + p*w; }
    return p * x;
}
inline float mtl_erfcinv(float x) { return mtl_erfinv(1.0f - x); }
"""
PRELUDE = """#include <metal_stdlib>
""" + "".join(f"#define {f}f {LIBM_MAP[f]}\n" for f in LIBM) + "".join(f"#define {f}f {LIBM_MAP[f]}\n" for f in ("fabs", "erf", "erfc", "erfinv", "erfcinv")) + ERF + """
#define WP_NO_CRT 1
#define WP_API
#define WP_NO_BFLOAT16 1
#define WP_NO_HALF_OPS 1
#define FLT_MAX 3.402823466e+38F
#define FLT_EPSILON 1.192092896e-07F
#define INT_MAX 2147483647
#define assert(x)
#define printf(...)
#define _wp_assert(...)
#define __builtin_popcount(x) metal::popcount(x)
#define __builtin_popcountll(x) metal::popcount(x)
#define fmaf metal::fma
#define fabs(x) metal::abs(x)
inline float mtl_cbrt(float x) { return metal::sign(x) * metal::pow(metal::abs(x), 1.0f / 3.0f); }
#define memcpy __builtin_memcpy
"""

CORE.remove("crt.h")


# Metal member functions carry the address space of `this`. Warp's mutable accessors are written for
# thread objects; kernels also call them on array elements in place (device), e.g.
# `wp::index(arr, i).component_ref(k)`. Give each one a device twin.
DEVICE_TWIN = re.compile(r"(?P<indent>[ \t]+)(?P<head>(?:inline )?CUDA_CALLABLE (?:inline )?Type) thread& "
                         r"(?P<name>component_ref|element_ref|operator\[\])\((?P<args>int \w+(?:, int \w+)*)\)\n"
                         r"(?P<body>(?P=indent)\{.*?\n(?P=indent)\})", re.S)


def add_device_twins(text: str) -> str:
    def twin(m):
        body = m.group("body")
        return (m.group(0) + "\n" + m.group("indent") + f"{m.group('head')} device& {m.group('name')}({m.group('args')}) device\n" + body)
    return DEVICE_TWIN.sub(twin, text)


# Warp's generic `T& operator+=(T& a, const T& b)` (and -=) can't deduce T when b is an array element
# (`device T&`), as in array.h's adjoints: `adj_value += g` with `T device& g = index(adj_buf, i)`.
# Add overloads taking a device rhs; add()/sub() take thread refs, so copy the element first.
# Once CONST_REF has made b by-value (`const T b`), it already binds a device lvalue and needs no twin;
# adding one then would make the call ambiguous.
DEVICE_RHS_OPS = re.compile(r"template <typename T> CUDA_CALLABLE inline T thread& operator(?P<op>[+-])=\(T thread& a, const T(?P<ref> thread&)? ?b\)\n\{\n    a = (?P<fn>add|sub)\(a, b\);\n    return a;\n\}")


def add_device_rhs_ops(text: str) -> str:
    def twin(m):
        if not m.group("ref"):
            return m.group(0)
        return (m.group(0) + f"\ntemplate <typename T> CUDA_CALLABLE inline T thread& operator{m.group('op')}=(T thread& a, const T device& b)"
                f"\n{{\n    T b_ = b;\n    a = {m.group('fn')}(a, b_);\n    return a;\n}}")
    out, n = DEVICE_RHS_OPS.subn(twin, text)
    assert n == 2, f"expected Warp's generic += and -= templates, found {n}"
    return out


_HEADER = None


def build_header() -> str:
    """Warp's native headers, converted to MSL (no kernels). Cached per process."""
    global _HEADER
    if _HEADER is None:
        seen.clear(); STATS.clear(); DROPPED.clear()
        _HEADER = PRELUDE + add_device_rhs_ops(add_device_twins(filter_chunks(inline("builtin.h"), STATS)))
    return _HEADER


def check(argv):
    from .runtime import dev
    import Metal
    src = build_header() + "\nkernel void _probe() {}\n"
    print("dropped top-level decls:", STATS["dropped"])
    out = pathlib.Path(__file__).parent.parent / "build" / "warp_core.metal"
    out.parent.mkdir(exist_ok=True); out.write_text(src)
    print(f"{src.count(chr(10))} lines")
    try:
        lib, err = dev.newLibraryWithSource_options_error_(src, Metal.MTLCompileOptions.new(), None)
        if lib is None:
            raise RuntimeError(str(err.localizedDescription()))
        print("COMPILED CLEAN")
    except RuntimeError as e:
        msg = str(e)
        errs = re.findall(r"program_source:(\d+):\d+: error: (.*)", msg)
        print(f"{len(errs)} errors reported (compiler may stop early)")
        kinds = collections.Counter(re.sub(r"'[^']*'", "'X'", e) for _, e in errs)
        for k, c in kinds.most_common(25):
            print(f"{c:4d}  {k}")
        lines = src.splitlines()
        print("--- first errors in context:")
        for ln, e in errs[:int(argv[1]) if len(argv) > 1 else 8]:
            print(f"L{ln}: {e}\n      {lines[int(ln)-1].strip()[:150]}")


if __name__ == "__main__":
    check(sys.argv)
