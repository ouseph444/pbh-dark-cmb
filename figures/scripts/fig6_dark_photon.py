"""Figure 6: dark photon.  Left: limits on f_PBH for m = 5 MeV.  Right: gain over nucleosynthesis for black holes of 1e12 g."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

from matplotlib.colors import LinearSegmentedColormap
d = pd.read_csv(DATA / "dark_photon_limits.csv"); d = d[d.mass_loss == "gradual"]; mc = pd.read_csv(DATA / "mcmc_limits.csv")
fig, ax = plt.subplots(1, 2, figsize=fig_size(fraction=2, subplots=(1, 2), ratio=0.92))
a = ax[0]; T = {5e8: (NORD["orange"][0], "-", r"$5\times10^{8}$ s"), 5e10: (NORD["red"][0], "--", r"$5\times10^{10}$ s"), 5e11: (NORD["blue"][0], "-.", r"$5\times10^{11}$ s")}
for t, (c, ls, lab) in T.items():
    x = d[(d.mA_MeV == 5) & (d.tau_s == t)].sort_values("M_g"); a.plot(x.M_g, x.f95_corrected, color=c, ls=ls, lw=1.3, label=r"$\tau_{A'}=$" + lab)
m = mc[mc.scenario == "DP_5MeV_tau5e10"]; a.errorbar(m.M_g, m.f95, yerr=m.err, fmt="s", color=NORD["red"][0], ms=4, mec="k", mew=0.5, elinewidth=0.6)
x, y = load_spectrum(DATA / "published_BBN_Acharya2020.csv"); a.plot(x, y, color=NORD["green"][0], lw=1.6); a.text(1.35e12, 5e-5, "BBN (SM only)", color="#1B6B1B", fontsize=8)
x, y = load_spectrum(DATA / "published_FIRAS_Acharya2019.csv"); a.plot(x, y, color=NORD["navy"][3], lw=1.0, ls=(0, (6, 1.5))); a.text(1.05e12, 1.5e-2, "FIRAS (SM only)", color=NORD["navy"][1], fontsize=8)
s = pd.read_csv(DATA / "dark_radiation_limits.csv"); s = s[(s.mass_loss == "gradual") & (s.scenario == "SM") & (s.M_g <= 1e14)]
a.plot(s.M_g, s.f95_corrected, color="k", lw=1.6); a.text(2.75e13, 1.0e-9, "CMB\n(SM)", fontsize=8)
x, y = load_spectrum(DATA / "published_CMB_Acharya2020.csv"); k = x <= 3e13; a.plot(x[k], y[k], color="k", lw=0.9, ls=(0, (1.5, 1.5))); a.text(1.45e13, 2.2e-6, "CMB, A&K\n(SM only)", fontsize=7)   # published limit for SM holes, reaches 1.1e13 g
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(8e11, 6e13); a.set_ylim(1e-11, 0.2); a.set_xlabel(r"$M_{\rm PBH}$ [g]"); a.set_ylabel(r"$f_{\rm PBH}$ (95% upper limit)")
a.legend(loc="lower left", frameon=False, handlelength=2.6, labelspacing=0.2, title=r"CMB, $m_{A'}=5$ MeV", title_fontsize=8); a.text(0.97, 0.97, "(a)", transform=a.transAxes, va="top", ha="right", fontsize=10)

a = ax[1]; q = d[(d.M_g == 1e12) & d.mA_MeV.notna()].copy(); q["gain"] = np.log10(q.BBN_SM_holes / q.f95_corrected)
G = q.pivot(index="tau_s", columns="mA_MeV", values="gain"); E = q.pivot(index="tau_s", columns="mA_MeV", values="eps"); lm, lt = np.log(G.columns.values), np.log(G.index.values)
mm, tt = np.linspace(lm[0], lm[-1], 200), np.linspace(lt[0], lt[-1], 200)
F = lambda A: np.array([np.interp(mm, lm, r) for r in np.array([np.interp(tt, lt, c, left=np.nan) for c in A.T.values]).T])
E = E.copy(); E.loc[1e8, 100.0] = E.loc[5e8, 100.0] * np.sqrt(5)                       # coupling of the case left out (helium-3), for the grid only
ZZ, EE = F(G), np.exp(F(np.log(E))); cm = LinearSegmentedColormap.from_list("ob", [NORD["orange"][0], "white", NORD["blue"][0]])
MM = np.broadcast_to(np.exp(mm), EE.shape); Zm = np.ma.masked_invalid(ZZ)
p = a.pcolormesh(MM, EE, Zm, cmap=cm, vmin=-2, vmax=2, shading="nearest", rasterized=True)
a.contour(MM, EE, np.nan_to_num(ZZ, nan=-2), levels=[0], colors="k", linewidths=1.2)
a.plot(q.mA_MeV, q.eps, ".", color="k", ms=3)
a.contour(MM, EE, Zm.mask.astype(float), levels=[0.5], colors="k", linewidths=0.5)
for k in (0, -1): a.plot(np.exp(mm), np.where(Zm.mask[k], np.nan, EE[k]), color="k", lw=0.5)
for k in (0, -1): a.plot(np.full(len(tt), np.exp(mm[k])), np.where(Zm.mask[:, k], np.nan, EE[:, k]), color="k", lw=0.5)
r = pd.read_csv(DATA / "fradette2014_fig1_regions.csv")
for name, c in (("CMB", NORD["gray"][0]), ("D_H", NORD["navy"][3]), ("He3_D", NORD["navy"][3])):
    x = r[r.region == name]; a.fill(x.m_MeV, x.eps, color=c, alpha=0.45, lw=0)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1.022, 200); a.set_ylim(1e-17, 3e-13); a.set_xlabel(r"$m_{A'}$ [MeV]"); a.set_ylabel(r"Kinetic mixing $\varepsilon$")
a.text(1.6, 3e-17, "relic $A'$: CMB", fontsize=8); a.text(9, 1.3e-13, "relic $A'$: BBN", fontsize=8); a.text(0.03, 0.97, "(b)", transform=a.transAxes, va="top", fontsize=10)
c = fig.colorbar(p, ax=a, pad=0.03); c.set_ticks([-2, -1, 0, 1, 2]); c.set_ticklabels(["0.01", "0.1", "1", "10", "100"]); c.set_label(r"$f_{\rm BBN}\,/\,f_{\rm CMB}$ at $M_{\rm PBH}=10^{12}$ g")
fig.subplots_adjust(wspace=0.32)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig6_dark_photon.{e}")
