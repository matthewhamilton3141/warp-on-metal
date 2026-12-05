import pathlib, sys

import warp as wp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
wp.config.quiet = True
wp.init()
