#!/usr/bin/env python
"""Accuracy check: repeats 9 key limits with finer numerical settings (gradual quark-hadron switch).
  env/bin/python run_accuracy.py
Writes run_accuracy.log and accuracy.csv.  Finished variants are skipped when started again."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import argparse, json, sys, time, warnings
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/opt/pbh_recast"); ap.add_argument("--workers", type=int, default=60)
ap.add_argument("--test", action="store_true"); A = ap.parse_args(); W = A.root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbhrecast_v7 as pr
warnings.filterwarnings("ignore", category=RuntimeWarning)
log = open(f"{W}/run_accuracy.log", "a")
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()
CASES = [("SM", 3e13), ("SM", 4e13), ("SM", 1e14), ("DR_scalar_N10", 3e13), ("DR_scalar_N10", 4e13), ("DR_scalar_N100", 5e13),
         ("ALP_10MeV_late", 1e13), ("DP_5MeV_late", 3e12), ("DP_5MeV_late", 1e13)]
# name: (DarkHistory step, black hole masses in the emission grid, energies per spectrum)
VARIANTS = {"base": (12, 211, 300), "finer_time": (4, 211, 300), "finer_masses": (12, 421, 300), "finer_energies": (12, 211, 600)}
if A.test:
    CASES = [("SM", 3e13), ("DP_5MeV_late", 1e13)]; VARIANTS = {"base": (12, 43, 100), "finer_masses": (12, 85, 100)}
say("=== accuracy check started"); res = {}
for name, (step, nM, nE) in VARIANTS.items():
    c = pr.Config(blackhawk_dir=f"{W}/blackhawk_v2.3", class_dir=f"{W}/class_public", planck_lite_dir=f"{W}/planck-lite-py", dh_data_dir=f"{W}/dh_data",
                  work_dir=f"{W}/run_v7_{name}", bh_mass_grid=(8.0, 18.5, nM), E_number=nE, T_switch_GeV=0.35, n_workers=A.workers, dh_workers=9,
                  dh_coarsen=step, deposition="onthespot" if A.test else "darkhistory")
    out = f"{c.work_dir}/limits.json"
    if not os.path.exists(out):
        pr.gradual_emission(c); lims, _ = pr.run_cases(c, CASES, lambda m: say(f"{name:15s}", m))
        json.dump([{k: v for k, v in r.items() if k != "class_params"} for r in lims], open(out, "w"), default=float)
    res[name] = {(r["scenario"], r["M"]): r for r in json.load(open(out))}
rows = []
for c in CASES:
    b = res["base"][c]["f95"]; rows.append(dict(scenario=c[0], M=c[1], f95_base=b, **{f"{n}_over_base": res[n][c]["f95"] / b for n in VARIANTS if n != "base"},
                                               status=" | ".join(res[n][c]["status"] for n in VARIANTS)))
df = pd.DataFrame(rows); df.to_csv(f"{W}/accuracy.csv", index=False); say("\n" + df.drop(columns="status").to_string(index=False, float_format=lambda v: f"{v:.4g}"))
say("=== ALL DONE")
