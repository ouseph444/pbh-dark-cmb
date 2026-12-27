"""Figure 5: visible energy at the limit, f95 * X_vis, against the redshift of evaporation, for every dark radiation case with a reliable limit."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

d = pd.read_csv(DATA / "dark_radiation_limits.csv"); d = d[(d.mass_loss == "gradual") & (d.z_evap < 1200) & (d.z_evap > 25)].copy(); d["E"] = d.f95_corrected * d.visible
mc = pd.read_csv(DATA / "mcmc_limits.csv").merge(d[["scenario", "M_g", "z_evap", "visible"]], on=["scenario", "M_g"]); mc["E"] = mc.f95 * mc.visible; mc["dE"] = mc.err * mc.visible
fig, ax = plt.subplots(figsize=fig_size(ratio=0.75, fraction=1.2)); s = d[d.scenario == "SM"].sort_values("z_evap")
ax.fill_between(s.z_evap, 0.75 * s.E, 1.25 * s.E, color=NORD["gray"][0], alpha=0.3, lw=0); ax.plot(s.z_evap, s.E, "k-", lw=1.4, label="SM")
for key, c, mk, lab in (("scalar", NORD["blue"][0], "o", "scalars"), ("fermion", NORD["orange"][0], "v", "fermions"), ("vector", NORD["green"][0], "^", "vectors")):
    x = d[d.scenario.str.contains(key)]; ax.plot(x.z_evap, x.E, mk, color=c, ms=3.6, mew=0, label=lab)
ax.errorbar(mc.z_evap, mc.E, yerr=mc.dE, fmt="s", color="none", mfc="none", mec=NORD["red"][0], ecolor=NORD["red"][0], ms=5, mew=0.9, elinewidth=0.7, capsize=0, label="full MCMC")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(22, 1300); ax.set_ylim(6e-12, 2.5e-9)
ax.set_xlabel(r"Redshift of evaporation $z_{\rm evap}$"); ax.set_ylabel(r"$X_{\rm vis}\,f_{95}$"); ax.legend(loc="lower left", frameon=False, numpoints=1, labelspacing=0.25, handletextpad=0.4)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig5_scaling.{e}")
