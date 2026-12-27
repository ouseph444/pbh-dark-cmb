"""Draw every figure of the paper:  python make_all.py   (needs numpy, pandas and matplotlib)"""
import runpy
from pathlib import Path
import matplotlib, matplotlib.pyplot
matplotlib.use("Agg")
for f in sorted(Path(__file__).resolve().parent.glob("fig*.py")):
    print("drawing", f.stem); runpy.run_path(str(f), run_name="__main__"); matplotlib.pyplot.close("all")
print("done: see the figures folder")
