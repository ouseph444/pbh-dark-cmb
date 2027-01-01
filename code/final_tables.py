#!/usr/bin/env python
"""Fit the correction factor F(z_evap) and apply it to the fast limits (the last step of the pipeline).

  python code/final_tables.py            fits F, builds the final tables and compares them with figures/data/
  python code/final_tables.py --write    also writes them to figures/data/

Input: limits/scan_limits.csv, limits/darkphoton_limits.csv and mcmc/mcmc_limits.csv.  Needs numpy, pandas and scipy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figures" / "data"
Z_MIN = 25.0                 # lowest redshift of evaporation covered by the MCMC points
FLOOR = 0.03                 # relative error added in quadrature to the statistical error of the MCMC limits


def factor(log10_z, plateau, slope, knee):
    """F is constant above the knee and falls linearly in log10(z) below it."""
    return plateau - slope * np.clip(knee - log10_z, 0, None)


def fit(points):
    r = points.mcmc_over_fast
    return curve_fit(factor, np.log10(points.z_evap), r, p0=(0.95, 0.6, 2.3), sigma=r * np.hypot(points.err / points.f95, FLOOR))[0]


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--write", action="store_true", help="write the tables to figures/data/")
args = ap.parse_args()

scan = pd.read_csv(ROOT / "limits" / "scan_limits.csv").rename(columns={"M": "M_g"})
photon = pd.read_csv(ROOT / "limits" / "darkphoton_limits.csv").rename(columns={"M": "M_g", "f95": "f95_fast"})
mcmc = pd.read_csv(ROOT / "mcmc" / "mcmc_limits.csv")

# 1. ratio of the MCMC limit to the fast limit at the 17 points without a dark photon
fast = scan[scan.mass_loss == "gradual"][["scenario", "M_g", "z_evap", "f95"]].rename(columns={"f95": "fast"})
points = mcmc[~mcmc.scenario.str.startswith("DP")][["run", "scenario", "M_g", "f95", "err"]].merge(fast, on=["scenario", "M_g"])
points["mcmc_over_fast"] = points.f95 / points.fast
points = points[["run", "scenario", "M_g", "z_evap", "f95", "err", "fast", "mcmc_over_fast"]].sort_values("z_evap")
best = fit(points)
print(f"F = {best[0]:.4f} above z = {10 ** best[2]:.0f}, and falls by {best[1]:.3f} per decade below")
left_out = [float(factor(np.log10(p.z_evap), *fit(points.drop(p.Index)))) / p.mcmc_over_fast - 1 for p in points.itertuples()]
print(f"each point predicted from the others: rms error {np.sqrt(np.mean(np.square(left_out))):.1%}, largest {np.max(np.abs(left_out)):.1%}")

# 2. corrected limits: massless species with F(z_evap), dark photon with the constant value of F
good = scan[(scan.status == "ok") & (scan.z_evap >= Z_MIN)].copy()
good["correction"] = factor(np.log10(good.z_evap), *best)
good["f95_corrected"] = good.f95 * good.correction
good = good.rename(columns={"f95": "f95_fast"})[["mass_loss", "scenario", "M_g", "z_evap", "visible", "f95_fast", "correction", "f95_corrected"]]
photon["f95_corrected"] = (photon.f95_fast * best[0]).where(np.isfinite(photon.f95_fast))
photon = photon[["mass_loss", "scenario", "mA_MeV", "tau_s", "eps", "M_g", "z_evap", "f95_fast", "f95_corrected", "BBN_SM_holes", "f95_FIRAS", "status"]]
tables = {
    "figA1_correction_points.csv": points,
    "figA1_correction_fit.csv": pd.DataFrame([dict(plateau=best[0], slope_per_decade=best[1], knee_z=10 ** best[2])]),
    "dark_radiation_limits.csv": good,
    "dark_photon_limits.csv": photon,
}

# 3. compare with the tables of the paper, and write if asked
for name, new in tables.items():
    if (DATA / name).exists():
        old = pd.read_csv(DATA / name)
        same = len(old) == len(new)
        if same:
            a, b = (t.select_dtypes("number").to_numpy(float) for t in (old, new))
            ok = np.isfinite(a) & np.isfinite(b)
            same = np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a[ok], b[ok], rtol=2e-3, atol=0)
        print(f"{name}: {len(new)} rows, {'agrees with' if same else 'DIFFERS from'} figures/data/")
    if args.write:
        new.to_csv(DATA / name, index=False, float_format="%.5g")
if args.write:
    print("written to", DATA)
