"""Figure 2: free-electron fraction relative to LCDM, for the same abundance f_PBH (the Standard Model limit at each mass), reionisation redshift fixed."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

d = pd.read_csv(DATA / "fig2_ionisation.csv")
M = [(3e13, r"$M_{\rm PBH}=3\times10^{13}$ g"), (6.5e13, r"$M_{\rm PBH}=6.5\times10^{13}$ g"), (1.2e14, r"$M_{\rm PBH}=1.2\times10^{14}$ g")]
S = {"SM": ("k", "-", "SM"), "Ns10": (NORD["blue"][0], "-", "$N_s=10$"), "Ns100": (NORD["red"][0], "--", "$N_s=100$"), "Ns1000": (NORD["purple"][0], ":", "$N_s=1000$")}
YL = [(0.95, 1.4), (0.8, 40), (0.7, 400)]
fig, ax = plt.subplots(3, 1, figsize=fig_size(ratio=0.52, subplots=(3, 1)), sharex=True)
ref = d[d.case == "LCDM"].x_e.values
for i, (a, (m, title)) in enumerate(zip(ax, M)):
    for case, (c, ls, lab) in S.items():
        x = d[(d.M_g == m) & (d.case == case)]
        if len(x): a.plot(1 + x.z, x.x_e / ref, color=c, ls=ls, lw=1.2, label=lab)
    a.axhline(1, color=NORD["gray"][0], lw=0.6); a.set_xscale("log"); a.set_xlim(2000, 9); a.set_ylim(*YL[i])
    if i: a.set_yscale("log")
    a.text(0.03, 0.93, title, transform=a.transAxes, va="top", fontsize=9)
    a.set_ylabel(r"$x_e\,/\,x_e^{\Lambda{\rm CDM}}$")
ax[0].set_yticks([1.0, 1.1, 1.2, 1.3])
ax[1].set_yticks([1, 10]); ax[1].set_yticklabels(["1", "10"]); ax[2].set_yticks([1, 10, 100]); ax[2].set_yticklabels(["1", "10", "100"])
ax[2].legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False, handlelength=2.4, labelspacing=0.15)
ax[-1].set_xlabel("$1+z$"); fig.align_ylabels(ax); fig.subplots_adjust(hspace=0.06)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig2_ionisation.{e}")
