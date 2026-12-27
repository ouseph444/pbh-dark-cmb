"""Figure 4: ratio of the dark radiation limit to the Standard Model limit, for N_s scalars and black hole mass."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

from matplotlib.colors import LinearSegmentedColormap
d = pd.read_csv(DATA / "dark_radiation_limits.csv"); mc = pd.read_csv(DATA / "mcmc_limits.csv"); d = d[d.mass_loss == "gradual"]
L = d.pivot(index="M_g", columns="scenario", values="f95_corrected"); N = np.array([1, 3, 10, 30, 100, 300, 1000]); M = L.index[(L.index >= 2e13) & (L.index <= 1.2e14)]
R = np.log2(np.array([(L.loc[M, f"DR_scalar_N{n}"] / L.loc[M, "SM"]).values for n in N]))                       # rows N_s, columns mass
x, y = np.linspace(np.log(M[0]), np.log(M[-1]), 300), np.linspace(0, 3, 300)                                     # interpolation: linear in log2(ratio), ln M, log10 N_s
G = np.array([np.interp(x, np.log(M), r, right=np.nan) for r in np.where(np.isnan(R), 12.0, R)])                 # no limit = far weaker
Z = np.array([np.interp(y, np.log10(N), c) for c in G.T]).T
cm = LinearSegmentedColormap.from_list("rb", [NORD["blue"][0], "white", NORD["red"][0]])
fig, ax = plt.subplots(figsize=fig_size(ratio=0.78, fraction=1.15))
p = ax.pcolormesh(np.exp(x) / 1e13, 10 ** y, np.clip(Z, -1.5, 1.5), cmap=cm, vmin=-1.5, vmax=1.5, shading="gouraud", rasterized=True)
ax.contour(np.exp(x) / 1e13, 10 ** y, Z, levels=[0], colors="k", linewidths=1.2)
sm = mc[mc.scenario == "SM"].set_index("M_g").f95
for r in mc[mc.scenario.str.startswith("DR_scalar")].itertuples():
    v = r.f95 / sm[r.M_g]; ax.plot(r.M_g / 1e13, int(r.scenario.split("_N")[1]), "o" if v < 1 else "s", ms=5, mfc=cm(np.clip(np.log2(v) / 3 + 0.5, 0, 1)), mec="k", mew=0.8, clip_on=False, zorder=5)
ax.set_yscale("log"); ax.set_xlim(2, 12); # below N_s = 6 the change is within the numerical uncertainty above 3.5e13 g
ax.set_ylim(6, 1000); ax.set_xlabel(r"$M_{\rm PBH}\ [10^{13}\,{\rm g}]$"); ax.set_ylabel(r"Number of dark scalars $N_s$")
ax.text(3.0, 260, "weaker", fontsize=9); ax.text(7.5, 172, "stronger", fontsize=9, ha="center", va="center"); ax.text(9.2, 14, "weaker", fontsize=9)
c = fig.colorbar(p, ax=ax, pad=0.06); c.set_ticks(np.log2([0.35, 0.5, 0.7, 1, 1.4, 2, 2.8])); c.set_ticklabels([r"$\leq$0.35", "0.5", "0.7", "1", "1.4", "2", r"$\geq$2.8"]); c.set_label(r"$f_{95}\;/\;f_{95}^{\,\rm SM}$")
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig4_dark_radiation_map.{e}")
