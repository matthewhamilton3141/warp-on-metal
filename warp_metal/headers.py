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
CORE = ["crt.h", "builtin.h", "initializer_array.h", "vec.h", "mat.h", "quat.h", "spatial.h", "array.h", "range.h"]
seen = set()

REF = re.compile(r"(?<!device)(?<=[\w>\]])&(?=[\s)>,])")       # T& x  -> T thread& x
PTR = re.compile(r"(?<=[\w>\]])\*(?=[\s)>,])")      # T* x  -> T device* x

ELEMENT_REF = re.compile(r"(?<!const )(?<![\w:])(T|Type)&(?=[\s)>,])")  # array.h: T& is an element in device memory

def qualify(line: str, name: str = "") -> str:
    code, sep, comment = line.partition("//")
    if name in ("vec.h", "mat.h", "quat.h", "spatial.h"):
        code = re.sub(r"\bhalf\b(?!\s*>)", "half_", code)  # local variable named half; `half` is a Metal type
    if name == "array.h":
        code = ELEMENT_REF.sub(r"\1 device&", code)
    code = REF.sub(" thread&", code)
    code = PTR.sub(" device*", code)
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

DROP = re.compile(r"\bdouble\b|float64|\bhalf\b|float16|bfloat16|__device__|asm\s*\(|__nv_|__half|llabs|\.\.\.|index_sequence|fixedarray_t|print\(u?long \w+(, u?long \w+)?\)")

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

def filter_chunks(text: str, stats) -> str:
    out = []
    for c in chunks(text):
        if c.lstrip().startswith("#") or re.match(r"\s*(namespace\s+\w+\s*\{|\}\s*//)", c):
            out.append(c); continue
        if DROP.search(c):
            stats["dropped"] += 1; continue
        out.append(c)
    return "\n".join(out)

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
inline float mtl_cbrt(float x) { return metal::sign(x) * metal::pow(metal::abs(x), 1.0f / 3.0f); }
#define memcpy __builtin_memcpy
"""

CORE.remove("crt.h")


_HEADER = None


def build_header() -> str:
    """Warp's native headers, converted to MSL (no kernels). Cached per process."""
    global _HEADER
    if _HEADER is None:
        seen.clear(); STATS.clear()
        _HEADER = PRELUDE + filter_chunks(inline("builtin.h"), STATS)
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
