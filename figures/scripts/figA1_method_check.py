"""Figure A1: full MCMC limit divided by the fast limit, against the redshift of evaporation, with the fitted correction."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

k = pd.read_csv(DATA / "figA1_correction_points.csv"); p = pd.read_csv(DATA / "figA1_correction_fit.csv").iloc[0]
fig, ax = plt.subplots(figsize=fig_size())
z = np.geomspace(20, 1500, 300); f = p.plateau - p.slope_per_decade * np.clip(np.log10(p.knee_z / z), 0, None)
ax.fill_between(z, 0.94 * f, 1.06 * f, color=NORD["gray"][0], alpha=0.3, lw=0); ax.plot(z, f, "k-", lw=1.2)
S = {"SM": ("k", "o", "SM"), "DR_scalar_N10": (NORD["blue"][0], "o", "$N_s=10$"), "DR_scalar_N30": (NORD["orange"][0], "v", "$N_s=30$"), "DR_scalar_N100": (NORD["red"][0], "s", "$N_s=100$"), "DR_scalar_N300": (NORD["green"][0], "^", "$N_s=300$"), "DR_scalar_N1000": (NORD["purple"][0], "D", "$N_s=1000$")}
for s, (c, mk, lab) in S.items():
    x = k[k.scenario == s]; ax.errorbar(x.z_evap, x.mcmc_over_fast, yerr=x.mcmc_over_fast * x.err / x.f95, fmt=mk, color=c, ms=4, mec="k", mew=0.5, elinewidth=0.7, capsize=0, label=lab)
ax.set_xscale("log"); ax.set_xlim(20, 1500); ax.set_ylim(0.3, 1.2); ax.set_xlabel(r"Redshift of evaporation $z_{\rm evap}$"); ax.set_ylabel(r"$f_{95}^{\,\rm MCMC}\;/\;f_{95}^{\,\rm fast}$")
ax.legend(loc="lower right", frameon=False, numpoints=1, ncol=2, columnspacing=0.8, handletextpad=0.2, labelspacing=0.2)
for e in ("pdf", "png"): fig.savefig(FIGS / f"figA1_method_check.{e}")
