"""Compile one test kernel through warp_on_metal and show each error with its source line."""
import re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import warp as wp
wp.config.quiet = True; wp.init()
import Metal
from warp_metal import runtime as wm
import kernels  # test kernels live here
k = getattr(kernels, sys.argv[1] if len(sys.argv) > 1 else "integrate")
msl, kernels = wm.to_msl(wm.cuda_source(k), wm.HEADER)
(pathlib.Path(__file__).resolve().parents[1] / "build" / f"{k.key}.metal").write_text(msl)
lib, err = wm.dev.newLibraryWithSource_options_error_(msl, Metal.MTLCompileOptions.new(), None)
if lib is not None:
    print("OK"); sys.exit()
m = str(err.localizedDescription()); lines = msl.splitlines()
for line in m.splitlines():
    g = re.match(r"program_source:(\d+):\d+: (error|note): (.*)", line)
    if g and (g.group(2) == "error" or "instantiation" in g.group(3) or "candidate" in g.group(3)):
        print(f"L{g.group(1)} {g.group(2)}: {g.group(3)[:160]}\n     {lines[int(g.group(1))-1].strip()[:160]}")
