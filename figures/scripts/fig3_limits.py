"""Figure 3 (main result): 95% limits on f_PBH with dark radiation, and their ratio to the Standard Model limit."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jcap_style import *
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

d = pd.read_csv(DATA / "dark_radiation_limits.csv"); mc = pd.read_csv(DATA / "mcmc_limits.csv")
L = d.pivot_table(index="M_g", columns=["mass_loss", "scenario"], values="f95_corrected")
S = {"SM": ("k", "-", "o", "SM"), "DR_scalar_N10": (NORD["blue"][0], "-", "o", "$N_s=10$"), "DR_scalar_N30": (NORD["orange"][0], (0, (6, 1.5)), "v", "$N_s=30$"),
     "DR_scalar_N100": (NORD["red"][0], "--", "s", "$N_s=100$"), "DR_scalar_N300": (NORD["green"][0], "-.", "^", "$N_s=300$"), "DR_scalar_N1000": (NORD["purple"][0], ":", "D", "$N_s=1000$")}
fig, ax = plt.subplots(2, 1, figsize=fig_size(ratio=0.72, fraction=1.35, subplots=(2, 1)), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
band = {}
for s, (c, ls, mk, lab) in S.items():
    y = L["gradual"][s].dropna(); r = (L["gradual"][s] / L["gradual"]["SM"]).dropna(); m = mc[mc.scenario == s]
    ax[0].plot(y.index / 1e13, y, color=c, ls=ls, lw=1.5 if s == "SM" else 1.2)
    ax[0].errorbar(m.M_g / 1e13, m.f95, yerr=m.err, fmt=mk, color=c, ms=3.8, mec="k", mew=0.5, elinewidth=0.6, capsize=0)
    if s == "SM":
        b = pd.concat([y, L["abrupt"][s]], axis=1).dropna(); ax[0].fill_between(b.index / 1e13, b.iloc[:, 0], b.iloc[:, 1], color="k", alpha=0.15, lw=0)
    else:
        ax[1].plot(r.index / 1e13, r, color=c, ls=ls, lw=1.3)
        q = m.merge(mc[mc.scenario == "SM"], on="M_g", suffixes=("", "_sm")); v = q.f95 / q.f95_sm
        ax[1].errorbar(q.M_g / 1e13, v, yerr=v * np.hypot(q.err / q.f95, q.err_sm / q.f95_sm), fmt=mk, color=c, ms=3.8, mec="k", mew=0.5, elinewidth=0.6, capsize=0)
G = NORD["gray"][0]
for f, ls, lab in (("CMB_Acharya2020", "-", "Acharya & Khatri"), ("CMB_Stocker2018", "--", u"St\u00f6cker et al."), ("CMB_Lucca2019", ":", "Lucca et al."), ("CMB_Yin2026", "-.", "Yin et al.")):
    x, y = load_spectrum(DATA / f"published_{f}.csv"); g = np.geomspace(max(x.min(), 1.5e13), min(x.max(), 1.5e14), 300)
    ax[0].plot(g / 1e13, np.exp(np.interp(np.log(g), np.log(x), np.log(y))), color=G, ls=ls, lw=0.9)       # log-log interpolation between the published points
H = lambda **k: plt.Line2D([], [], **k)
K = [s for s in S if s != "SM"]
ax[1].legend([H(color=S[s][0], ls=S[s][1], marker=S[s][2], ms=3.8, mec="k", mew=0.5, lw=1.2) for s in K], [S[s][3] for s in K], loc="upper right", frameon=False, handlelength=2.8, labelspacing=0.2, numpoints=1)
ax[0].text(3.25, 2.05e-11, "SM", fontsize=9, ha="center", va="center")
ax[0].legend([H(color=G, ls=l, lw=1) for l in ("-", "--", ":", "-.")], ["Acharya & Khatri", u"St\u00f6cker et al.", "Lucca et al.", "Yin et al."], loc="lower right", frameon=False, handlelength=2.6, labelspacing=0.2, fontsize=7.5)
ax[0].set_yscale("log"); ax[0].set_ylim(1.4e-11, 1e-7); ax[0].set_ylabel(r"$f_{\rm PBH}$ (95% upper limit)")
ax[1].axhline(1, color="k", lw=0.6); ax[1].set_yscale("log"); ax[1].set_ylim(0.3, 6); ax[1].set_yticks([0.3, 0.5, 1, 2, 5]); ax[1].set_yticklabels(["0.3", "0.5", "1", "2", "5"])
ax[1].yaxis.set_minor_formatter(plt.NullFormatter()); ax[1].set_ylabel(r"$f_{95}\;/\;f_{95}^{\,\rm SM}$"); ax[1].set_xlim(2, 12.4); ax[1].set_xlabel(r"$M_{\rm PBH}\ [10^{13}\,{\rm g}]$")
fig.subplots_adjust(hspace=0.06)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig3_limits.{e}")
