"""Draw the two diagrams of the README:  python docs/make_diagrams.py   (needs matplotlib only)"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "images"
INK, BLUE, NAVY, GREEN, ORANGE, PURPLE, GRAY = "#1B1F27", "#1F6AA5", "#3B4252", "#1E7B34", "#A85200", "#6F4A9E", "#5A6270"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "savefig.facecolor": "white"})


def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10 * w); ax.set_ylim(0, 10 * h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, color, title, code, lines, script=None):
    """One step: coloured title bar, code name, short description, script at the bottom (lengths in 0.1 inch)."""
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=color, lw=1.4, zorder=2))
    ax.add_patch(Rectangle((x, y + h - 3.2), w, 3.2, fc=color, ec=color, lw=1.4, zorder=3))
    ax.text(x + 1, y + h - 1.65, title, color="white", fontsize=11, weight="bold", va="center", zorder=4)
    ax.text(x + 1, y + h - 5.0, code, color=color, fontsize=11.5, weight="bold", va="center", zorder=4)
    for i, s in enumerate(lines): ax.text(x + 1, y + h - 7.3 - 2.05 * i, s, color=INK, fontsize=10, va="center", zorder=4)
    if script: ax.text(x + 1, y + 1.35, script, color=GRAY, fontsize=9, family="DejaVu Sans Mono", va="center", zorder=4)


def arrow(ax, a, b, color=INK, label=None, at=None, ha="center", va="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, lw=1.6, color=color, shrinkA=0, shrinkB=0, zorder=5))
    if label: ax.text(*at, label, fontsize=9.5, color=INK, ha=ha, va=va, linespacing=1.25, zorder=6)


def pipeline():
    fig, ax = canvas(11, 6.6)
    W, x1, x2, x3 = 27, 1.5, 41.5, 81.5
    box(ax, x1, 46, W, 18, BLUE, "1  Hawking emission", "BlackHawk v2.3", ["SM particles, gravitons and", "dark species of spin 0, 1/2, 1", "(Hazma and PYTHIA tables)"], "build_emission_tables()")
    box(ax, x2, 46, W, 18, NAVY, "2  Evaporation and decays", "pbhrecast_v8.py", [r"mass loss $M(t)$, redshift $z_{\rm evap}$", "gradual quark–hadron switch", r"late decays $A'\to e^+e^-$"], "injection_history()")
    box(ax, x3, 46, W, 18, BLUE, "3  Energy deposition", "DarkHistory", ["heat, excitation, ionisation", "and low-energy photons", r"from $1+z=3000$ to $1+z=5$"], "deposition_darkhistory()")
    box(ax, x3, 17, W, 18, BLUE, "4  Recombination and CMB", "CLASS v3.4.5 + HyRec", [r"free-electron fraction $x_e(z)$", r"lensed $TT$, $TE$, $EE$ spectra", "unmodified source code"], "run_class()")
    box(ax, x2, 25, W, 15.8, NAVY, "5a  Fast limit", "plik-lite likelihood", [r"two low-$\ell$ $TT$ bins, prior on $\tau$", "418 + 196 scan cases"], "run_scan.py, run_darkphoton.py")
    box(ax, x2, 3, W, 15.8, BLUE, "5b  Full MCMC", "Cobaya v3.6.2", [r"Planck 2018 high-$\ell$, low-$\ell$, lensing", "20 cases"], "run_mcmc.py, run_mcmc2/3/4.py")
    box(ax, x1, 14, W, 18, GREEN, "6  Result", r"95% limits on $f_{\rm PBH}$", ["corrected fast limits:", r"$f_{95}=F(z_{\rm evap})\,f_{95}^{\rm fast}$", "and the MCMC limits"], "final_tables.py")
    arrow(ax, (x1 + W, 55), (x2, 55), label="power and\nspectra", at=((x1 + W + x2) / 2, 58.3))
    arrow(ax, (x2 + W, 55), (x3, 55), label="visible energy\nper time", at=((x2 + W + x3) / 2, 58.3))
    arrow(ax, (x3 + W / 2, 46), (x3 + W / 2, 35), label=r"$f_{\rm eff}(z)$ and" + "\nchannel fractions", at=(x3 + W / 2 + 1.2, 40.5), ha="left")
    arrow(ax, (x3, 29), (x2 + W, 32), label="CMB spectra", at=((x2 + W + x3) / 2, 34.0))
    arrow(ax, (x3, 21), (x2 + W, 12), label="CMB spectra", at=((x2 + W + x3) / 2 + 2.6, 13.4))
    arrow(ax, (x2 + W / 2, 18.8), (x2 + W / 2, 25), color=ORANGE, label=r"calibration $F(z_{\rm evap})$", at=(x2 + W / 2 + 1.0, 21.9), ha="left")
    arrow(ax, (x2, 32), (x1 + W, 26.5)); arrow(ax, (x2, 11), (x1 + W, 19.5))
    for i, (c, s) in enumerate(((BLUE, "external public code"), (NAVY, "this repository"), (GREEN, "output"))):
        ax.add_patch(Rectangle((1.5, 7.9 - 2.5 * i), 2.2, 1.6, fc=c, ec=c)); ax.text(4.6, 8.7 - 2.5 * i, s, fontsize=10, va="center", color=INK)
    fig.savefig(OUT / "pipeline.png", dpi=200); return fig


def data_flow():
    fig, ax = canvas(11, 6.4)
    X = [1.5, 31.5, 60.0, 92.0]; WD = [23, 22, 25.5, 16.5]; H = 4.6
    for x, w, s in zip(X, WD, ("Run script  (code/)", "Result table", "Plot data  (figures/data/)", "Paper figure")):
        ax.text(x + w / 2, 61.3, s, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.plot([x, x + w], [59.4, 59.4], color=INK, lw=1.2)
    N = {}
    def node(k, col, y, text, color, mono=True, ls="-"):
        x, w = X[col], WD[col]; N[k] = (x, x + w, y)
        ax.add_patch(FancyBboxPatch((x, y - H / 2), w, H, boxstyle="round,pad=0,rounding_size=0.7", fc="white", ec=color, lw=1.5, ls=ls, zorder=3))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=9 if mono else 10, family="DejaVu Sans Mono" if mono else "DejaVu Sans", color=INK, zorder=4, linespacing=1.2)
    node("scan", 0, 46, "run_scan.py", BLUE); node("dp", 0, 33, "run_darkphoton.py", ORANGE)
    node("mc", 0, 19, "first_run/run_mcmc.py\nrun_mcmc2.py ... 4.py", GREEN); node("acc", 0, 4, "first_run/run_accuracy.py", GRAY)
    node("thist", 1, 55, "scan histories, extra CLASS\nruns (not included)", BLUE, mono=False, ls="--"); node("tscan", 1, 46, "limits/\nscan_limits.csv", BLUE); node("tdp", 1, 33, "limits/\ndarkphoton_limits.csv", ORANGE)
    node("tmc", 1, 19, "mcmc/\nmcmc_limits.csv", GREEN); node("tacc", 1, 4, "limits/\naccuracy.csv", GRAY)
    for k, y, s, c in (("d1", 55, "fig1_energy_release.csv", BLUE), ("d2", 48, "fig2_ionisation.csv", BLUE), ("ddr", 41, "dark_radiation_limits.csv", BLUE),
                       ("dmc", 34, "mcmc_limits.csv", GREEN), ("dpub", 27, "published_*.csv\nfradette2014_*.csv", PURPLE), ("ddp", 20, "dark_photon_limits.csv", ORANGE), ("dA", 12, "figA1_correction_*.csv", GREEN)):
        node(k, 2, y, s, c)
    for i, s in enumerate(("Energy release", "Ionisation", "Limits", "Map of ratios", "Allowed energy", "Dark photon", "Correction F")):
        node(f"f{i+1}", 3, 55 - 7.17 * i, f"{i+1}  {s}", NAVY, mono=False)
    node("app", 3, 4, "Appendix A (text)", GRAY, mono=False)
    def link(a, b, c, dy=0.0, ls="-"):
        (_, xa, ya), (xb, _, yb) = N[a], N[b]
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb + dy), connectionstyle="arc3,rad=0", arrowstyle="-|>", mutation_scale=10, lw=1.3, ls=ls, color=c, shrinkA=0, shrinkB=0, zorder=2))
    for a, b, c, *d in (("scan", "thist", BLUE, -0.8, "--"), ("dp", "thist", ORANGE, -1.6, "--"), ("thist", "d1", BLUE, 0, "--"), ("thist", "d2", BLUE, 0, "--"),
                        ("scan", "tscan", BLUE), ("dp", "tdp", ORANGE), ("mc", "tmc", GREEN), ("acc", "tacc", GRAY), ("tscan", "ddr", BLUE), ("tdp", "ddp", ORANGE), ("tmc", "dmc", GREEN), ("tmc", "dA", GREEN), ("tscan", "dA", BLUE, 1.2),
                        ("d1", "f1", BLUE), ("d2", "f2", BLUE), ("ddr", "f3", BLUE, 1.2), ("ddr", "f4", BLUE, 0.9), ("ddr", "f5", BLUE, 0.9), ("ddr", "f6", BLUE, 1.7),
                        ("dmc", "f3", GREEN, 0), ("dmc", "f4", GREEN, -0.7), ("dmc", "f5", GREEN, -0.7), ("dmc", "f6", GREEN, 0.6), ("dpub", "f3", PURPLE, -1.3), ("dpub", "f6", PURPLE, -0.5),
                        ("ddp", "f6", ORANGE, -1.6), ("dA", "f7", GREEN), ("tacc", "app", GRAY)): link(a, b, c, *d)
    ax.text(X[1] + WD[1] / 2, 11.6, "final_tables.py fits F and\nwrites the corrected tables", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.3)
    ax.text(X[2] + WD[2] / 2, 7.9, "purple: published limits, read from figures", ha="center", va="center", fontsize=9, color=PURPLE)
    fig.savefig(OUT / "data_flow.png", dpi=200); return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); pipeline(); data_flow(); print("saved in", OUT)
