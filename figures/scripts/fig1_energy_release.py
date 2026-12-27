"""Figure 1: when the visible energy is released.  Left: dark radiation, 6.5e13 g.  Right: dark photon of 5 MeV, 1e13 g."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

d = pd.read_csv(DATA / "fig1_energy_release.csv")
fig, ax = plt.subplots(1, 2, figsize=fig_size(fraction=2, subplots=(1, 2), ratio=0.78))
A = {"SM": ("k", "-", "SM"), "Ns10": (NORD["blue"][0], "-", "$N_s=10$"), "Ns100": (NORD["red"][0], "--", "$N_s=100$"), "Ns1000": (NORD["purple"][0], ":", "$N_s=1000$")}
B = {"SM": ("k", "-", "SM"), "DP_5MeV_tau5e08": (NORD["orange"][0], "-", r"$\tau_{A'}=5\times10^{8}$ s"),
     "DP_5MeV_tau5e10": (NORD["red"][0], "--", r"$\tau_{A'}=5\times10^{10}$ s"), "DP_5MeV_tau5e11": (NORD["blue"][0], "-.", r"$\tau_{A'}=5\times10^{11}$ s")}
for a, panel, style in ((ax[0], "a", A), (ax[1], "b", B)):
    for case, (c, ls, lab) in style.items():
        x = d[(d.panel == panel) & (d.case == case)]
        y = x.dE_dln1pz.clip(lower=1e-12)                 # the drop marks the end of evaporation
        a.plot(1 + x.z, y, color=c, ls=ls, lw=1.8 if (panel == "b" and case == "SM") else 1.2, label=lab)
    a.axvspan(300, 1100, color=NORD["gray"][0], alpha=0.18, lw=0)
    a.set_xscale("log"); a.set_yscale("log"); a.invert_xaxis(); a.set_xlabel("$1+z$"); a.legend(loc="lower right" if panel == "a" else "upper right", bbox_to_anchor=(1, 0) if panel == "a" else (1, 0.92), frameon=False, handlelength=2.6, labelspacing=0.25)
ax[0].set_xlim(4000, 10); ax[0].set_ylim(1e-4, 40)
ax[1].set_xlim(6e4, 30); ax[1].set_ylim(1e-7, 2e3)
ax[0].set_ylabel(r"$M_{\rm PBH}^{-1}\;{\rm d}E_{\rm vis}/{\rm d}\ln(1+z)$")
ax[0].text(0.03, 0.96, r"(a) $M_{\rm PBH}=6.5\times10^{13}$ g", transform=ax[0].transAxes, va="top", fontsize=9)
ax[1].text(0.03, 0.96, r"(b) $M_{\rm PBH}=10^{13}$ g", transform=ax[1].transAxes, va="top", fontsize=9)
fig.subplots_adjust(wspace=0.22)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig1_energy_release.{e}")
