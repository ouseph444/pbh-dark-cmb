"""
pbhrecast — end-to-end recast of CMB-anisotropy, spectral-distortion and 21-cm limits
on evaporating primordial black holes (PBHs) when the holes also emit dark-sector states.

Chain of stages (each one writes its products to disk, so any stage can be re-run alone):

  1. emission   : BlackHawk v2.3 (BlackHawk_inst) on a grid of BH masses
                  - SM run  : primary + secondary (Hazma below T_switch, PYTHIA(new) above)
                  - dark run: primary-only spectrum of one extra species per (spin, mass), per dof
  2. evolution  : M(t) from the total emitted power (SM + N_dof x dark), for each initial mass
  3. decays     : unstable dark states (ALP -> gamma gamma, dark photon -> e+ e-) with
                  time-dependent Lorentz factor (momentum redshifts) -> delayed visible injection
  4. deposition : DarkHistory (custom time-dependent injection) -> f_c(z) per channel,
                  or the CLASS 'on-the-spot' fallback (f_c = 1 and CLASS's chi(x_e))
  5. CLASS      : injection passed to an unmodified CLASS v3 through
                  DM_decay (Gamma -> 0) + f_eff_type=from_file + chi_type=from_z_file
                  (validated against CLASS's own PBH_evaporation module)
  6. CMB limit  : (a) linearised Planck-2018 plik-lite (+2 low-l TT bins + tau prior) — fast
                  (b) Cobaya MCMC with the full Planck 2018 likelihoods — final numbers
  7. distortions: mu and y from CLASS's Green's-function module (FIRAS limits)
  8. 21 cm      : gas-temperature shift at cosmic dawn from DarkHistory (projection only)
  9. Delta N_eff: from the invisible dark-radiation energy density

Units: BlackHawk outputs are CGS / GeV; internally energies are GeV, times s, masses g.
DarkHistory expects eV, cm, s.  CLASS expects SI for injection rates.

Author: C. J. Ouseph (2026).  The physics codes
are those of their authors; cite BlackHawk, Hazma/PYTHIA, DarkHistory, CLASS, Planck,
and Cobaya as listed in the notebook.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # parallelism is over runs; one thread inside each run
import glob
import json
import math
import os
import re
import shutil
import subprocess
import multiprocessing as _mp
from concurrent.futures import ProcessPoolExecutor as _PPE


def ProcessPoolExecutor(n):
    # 'fork' lets DarkHistory's ~13 GB of tables, loaded once in the parent, be shared by all workers
    return _PPE(n, mp_context=_mp.get_context("fork"))


from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import interp1d, RegularGridInterpolator

_trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')

# ----------------------------------------------------------------------------------------
# constants (same values as BlackHawk's include.h where they overlap)
# ----------------------------------------------------------------------------------------
GEV_PER_G = 5.60958884e23          # mass_conversion in BlackHawk
TIME_CONV = 1.519267407e24         # GeV^-1 per second
ERG_PER_GEV = 1.602176634e-3
J_PER_GEV = 1.602176634e-10
EV_PER_GEV = 1e9
M_E = 0.5109989461e-3              # GeV
ALPHA_EM = 1 / 137.035999
MPC_CM = 3.0856775814913673e24
SEC_PER_GYR = 3.15576e16
C_CM = 2.99792458e10
G_CGS = 6.67430e-8
HBAR_GEV_S = 6.582119569e-25


# ----------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------
@dataclass
class DarkSpecies:
    """One dark-sector benchmark.

    kind: 'invisible'  stable or decaying to invisible states (dark radiation / DM)
          'alp_gg'     ALP decaying to two photons, width g^2 m^3 / (64 pi)
          'dp_ee'      dark photon decaying to e+e-, width (1/3) alpha eps^2 m (1+2r)sqrt(1-4r)
    spin: 0, 0.5, 1, 2 (BlackHawk greybody factors); dof: internal degrees of freedom
          (multiplies the single-dof BlackHawk spectrum).  Massive vectors: use dof=3.
    mass_GeV: rest mass; coupling: g_agg in GeV^-1 for ALPs, kinetic mixing eps for dark photons.
    """
    name: str
    kind: str = "invisible"
    spin: float = 0.0
    dof: float = 1.0
    mass_GeV: float = 0.0
    coupling: float = 0.0

    def width_GeV(self) -> float:
        m = self.mass_GeV
        if self.kind == "alp_gg":
            return self.coupling ** 2 * m ** 3 / (64 * math.pi)
        if self.kind == "dp_ee":
            if m <= 2 * M_E:
                return 0.0
            r = (M_E / m) ** 2
            return ALPHA_EM * self.coupling ** 2 * m / 3 * (1 + 2 * r) * math.sqrt(1 - 4 * r)
        return 0.0

    def lifetime_s(self) -> float:
        w = self.width_GeV()
        return np.inf if w <= 0 else HBAR_GEV_S / w


@dataclass
class Config:
    # paths
    blackhawk_dir: str = "blackhawk_v2.3"            # folder with BlackHawk_inst.x and src/tables
    class_dir: str = "class_public"                   # CLASS v3 source folder (built)
    planck_lite_dir: str = "planck-lite-py"           # github.com/heatherprince/planck-lite-py
    work_dir: str = "pbh_recast_work"
    dh_data_dir: str | None = None                    # DarkHistory data (Zenodo 10.5281/zenodo.13931543)
    # BlackHawk settings
    bh_mass_grid: tuple = (8.0, 18.5, 211)            # log10 Mmin, log10 Mmax, number of masses
    E_number: int = 300
    T_switch_GeV: float = 0.35                        # Hazma below, PYTHIA(new) above this T_H
    grav: int = 1                                     # include graviton emission in the SM run
    n_workers: int = 8
    fix_pythia_energy: bool = True                    # energy-conserving secondaries, see build_emission_tables
    keep_bh_output: bool = False
    # initial PBH masses to constrain [g]
    target_masses: tuple = tuple(np.round(np.logspace(11, 15, 17), -6))
    # dark benchmarks (empty list = SM-only validation)
    dark: list = field(default_factory=list)
    # cosmology (Planck 2018 TT,TE,EE+lowE+lensing best fit)
    h: float = 0.6736
    omega_b: float = 0.02237
    omega_cdm: float = 0.1200
    A_s: float = 2.100e-9
    n_s: float = 0.9649
    tau_reio: float = 0.0544
    T_cmb: float = 2.7255
    N_eff: float = 3.044
    # deposition
    deposition: str = "darkhistory"                   # 'darkhistory' or 'onthespot'
    dh_coarsen: int = 12                              # DarkHistory step dlnz = 0.001 * dh_coarsen
    dh_workers: int | None = None                     # None = n_workers (tables are shared, see run_depositions)
    dh_tf_mode: str = "table"                         # 'table' (needs the three 4.3 GB files) or 'nn'
    class_threads: int = 1                            # CLASS otherwise starts one thread per core in EVERY run
    # CLASS interface
    gamma_ref: float = 1e-30                          # DM_decay_Gamma used as a pure carrier [1/s]
    z_table_max: float = 2.0e7
    smooth_cells: float = 3.0                         # smoothing of f_eff(z) [grid cells]

    def bh_masses(self) -> np.ndarray:
        a, b, n = self.bh_mass_grid
        return np.logspace(a, b, int(n))

    def save(self, path=None):
        d = asdict(self)
        d["dark"] = [asdict(x) if isinstance(x, DarkSpecies) else x for x in self.dark]
        path = path or os.path.join(self.work_dir, "config.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(d, fh, indent=2, default=float)
        return path


# ----------------------------------------------------------------------------------------
# background cosmology (flat LCDM with massless neutrinos; agrees with CLASS to ~1e-3)
# ----------------------------------------------------------------------------------------
class Background:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        h = cfg.h
        self.H0 = 100 * h * 1e5 / MPC_CM                                  # 1/s
        rho_crit = 3 * self.H0 ** 2 / (8 * math.pi * G_CGS)               # g/cm^3
        a_rad = 7.5657e-15                                                # erg cm^-3 K^-4
        rho_g = a_rad * cfg.T_cmb ** 4 / C_CM ** 2                       # g/cm^3
        self.Og = rho_g / rho_crit
        self.Or = self.Og * (1 + cfg.N_eff * 7 / 8 * (4 / 11) ** (4 / 3))
        self.Om = (cfg.omega_b + cfg.omega_cdm) / h ** 2
        self.OL = 1 - self.Om - self.Or
        self.rho_cdm0_g = cfg.omega_cdm / h ** 2 * rho_crit               # g/cm^3
        self.rho_g0_GeV = rho_g * C_CM ** 2 / ERG_PER_GEV                # GeV/cm^3
        # tabulate t(a)
        lna = np.linspace(np.log(1e-12), 0, 20000)
        a = np.exp(lna)
        H = self.H(a)
        t = cumulative_trapezoid(1 / H, lna, initial=0) + 0.5 / (self.H0 * np.sqrt(self.Or)) * a[0] ** 2
        self._lna, self._lnt = lna, np.log(t)
        self.t0 = t[-1]

    def H(self, a):
        return self.H0 * np.sqrt(self.Or / a ** 4 + self.Om / a ** 3 + self.OL)

    def t_of_a(self, a):
        return np.exp(np.interp(np.log(a), self._lna, self._lnt))

    def a_of_t(self, t):
        return np.exp(np.interp(np.log(t), self._lnt, self._lna))

    def t_of_z(self, z):
        return self.t_of_a(1 / (1 + np.asarray(z, float)))

    def z_of_t(self, t):
        return 1 / self.a_of_t(np.asarray(t, float)) - 1


# ----------------------------------------------------------------------------------------
# STAGE 1 — BlackHawk
# ----------------------------------------------------------------------------------------
BH_TEMPLATE = """destination_folder = {dest}
full_output = 0
interpolation_method = 0
metric = 0
BH_number = 1
Mmin = {M:.10e}
Mmax = {M:.10e}
param_number = 1
amin = 0.
amax = 0.
Qmin = 0.
Qmax = 0.
epsilon_LQG = 1.5
a0_LQG = 0.
n = 0.
spectrum_choice = 0
spectrum_choice_param = 0
amplitude_lognormal = 1.
amplitude_lognormal2 = 1.
stand_dev_lognormal = 1.
crit_mass_lognormal = 1.
amplitude_powerlaw = 1.
eqstate_powerlaw = 0.3333
amplitude_critical_collapse = 1.
crit_mass_critical_collapse = 1.
amplitude_uniform = 1.
stand_dev_param_Gaussian = 1.
mean_param_Gaussian = 0.5
table = spin_distribution_BH.txt
tmin_manual = 0
tmin = 1.e-30
limit = 5000
BH_remnant = 0
M_remnant = 1e-4
E_number = {E_number}
Emin = {Emin:.6e}
Emax = {Emax:.6e}
grav = {grav}
add_DM = {add_DM}
m_DM = {m_DM:.6e}
spin_DM = {spin_DM}
dof_DM = 1.
primary_only = {primary_only}
hadronization_choice = {hadro}
"""


def T_hawking_GeV(M_g):
    return 1.05803e13 / np.asarray(M_g, float)          # Schwarzschild, T = 1/(8 pi G M)


def _read_bh_table(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    hdr = lines[1].split()
    data = np.loadtxt(lines[2:])
    return hdr, data


def run_blackhawk(cfg: Config, tag: str, M_g: float, *, sm: bool, spin_dm=0.0, m_dm=0.0):
    """One BlackHawk_inst run for a single Schwarzschild BH of mass M_g (number density 1 cm^-3,
    so outputs are per black hole, in GeV^-1 s^-1).  sm=True: SM primaries + secondaries.
    sm=False: primary-only run whose 'DM' column is the requested dark species (1 dof)."""
    bh = os.path.abspath(cfg.blackhawk_dir)
    T = float(T_hawking_GeV(M_g))
    if sm:
        hazma = T < cfg.T_switch_GeV
        hadro = 3 if hazma else 2
        Emin = 1.0e-6 if hazma else 1.0e-6
        Emax = 5.0 if hazma else min(1e5, max(50.0, 200 * T))
        add_dm, prim_only = 0, 0
    else:
        hadro, prim_only, add_dm = 2, 1, 1
        if m_dm > 0:
            Emin = m_dm * (1 + 1e-6)
            Emax = min(1e5, m_dm + 60 * T)
        else:
            Emin = max(1e-8, 1e-4 * T)
            Emax = min(1e5, 60 * T)
    par = BH_TEMPLATE.format(dest=tag, M=M_g, E_number=cfg.E_number, Emin=Emin, Emax=Emax,
                             grav=cfg.grav if sm else 0, add_DM=add_dm, m_DM=m_dm,
                             spin_DM=spin_dm, primary_only=prim_only, hadro=hadro)
    pfile = os.path.join(bh, f"par_{tag}.txt")
    with open(pfile, "w") as fh:
        fh.write(par)
    out = os.path.join(bh, "results", tag)
    if os.path.isdir(out):
        shutil.rmtree(out)
    r = subprocess.run(["./BlackHawk_inst.x", os.path.basename(pfile)], cwd=bh,
                       input="y\ny\ny\n", capture_output=True, text=True, timeout=3600)
    try:
        hp, prim = _read_bh_table(os.path.join(out, "instantaneous_primary_spectra.txt"))
        res = {"M": M_g, "T": T, "E_prim": prim[:, 0],
               "prim": {n: prim[:, i] for i, n in enumerate(hp) if i > 0}}
        if sm:
            hs, sec = _read_bh_table(os.path.join(out, "instantaneous_secondary_spectra.txt"))
            res["E_sec"] = sec[:, 0]
            res["sec"] = {n: sec[:, i] for i, n in enumerate(hs) if i > 0}
            res["hadro"] = hadro
    except Exception as exc:
        raise RuntimeError(f"BlackHawk run {tag} failed:\n{r.stdout[-2000:]}\n{r.stderr[-1000:]}") from exc
    finally:
        os.remove(pfile)
        if not cfg.keep_bh_output and os.path.isdir(out):
            shutil.rmtree(out)
    return res


def _energy_integral(E, dNdE):
    return _trapz(E * dNdE, E)


# common output energy grid for visible spectra (GeV)
E_OUT = np.logspace(-7, 5, 721)


def _resample(E, y, Enew):
    """log-log interpolation of a spectrum onto Enew (zero outside the input range)."""
    E = np.asarray(E); y = np.asarray(y)
    good = (y > 0) & np.isfinite(y)
    out = np.zeros_like(Enew)
    if good.sum() < 2:
        return out
    lx, ly = np.log(E[good]), np.log(y[good])
    m = (Enew >= E[good][0]) & (Enew <= E[good][-1])
    out[m] = np.exp(np.interp(np.log(Enew[m]), lx, ly))
    return out


def _bh_sm_job(args):
    cfg, M = args
    return run_blackhawk(cfg, f"sm_{M:.4e}", M, sm=True)


def _bh_dark_job(args):
    cfg, M, spin, m = args
    return run_blackhawk(cfg, f"dk_s{spin}_m{m:.3e}_{M:.4e}", M, sm=False, spin_dm=spin, m_dm=m)


def build_emission_tables(cfg: Config, verbose=True):
    """Stage 1: run BlackHawk over the mass grid and store per-BH power and visible spectra.

    Writes <work_dir>/emission_SM.npz and emission_dark_s<spin>_m<mass>.npz
    """
    os.makedirs(cfg.work_dir, exist_ok=True)
    Ms = cfg.bh_masses()
    path_sm = os.path.join(cfg.work_dir, "emission_SM.npz")
    if not os.path.exists(path_sm):
        with ProcessPoolExecutor(cfg.n_workers) as ex:
            runs = list(ex.map(_bh_sm_job, [(cfg, M) for M in Ms]))
        P_tot = np.zeros(len(Ms)); P_gam = np.zeros(len(Ms)); P_ele = np.zeros(len(Ms))
        P_prim = {}
        S_gam = np.zeros((len(Ms), E_OUT.size)); S_ele = np.zeros_like(S_gam)
        hadro = np.zeros(len(Ms), int); kappa = np.ones(len(Ms))
        for i, r in enumerate(runs):
            for n, y in r["prim"].items():
                P = _energy_integral(r["E_prim"], y)
                P_prim.setdefault(n, np.zeros(len(Ms)))[i] = P
                P_tot[i] += P
            S_gam[i] = _resample(r["E_sec"], r["sec"]["photon"], E_OUT)
            S_ele[i] = _resample(r["E_sec"], r["sec"]["electron"], E_OUT)
            # BlackHawk's PYTHIA tables start at 5 GeV: for T < ~1 GeV most quarks and gluons are below that and
            # up to ~65% of their energy is missing from the secondaries.  Restore energy conservation by scaling
            # all secondaries by kappa = P_primary (without gravitons) / P_secondary; spectral shapes are kept.
            if cfg.fix_pythia_energy and r["hadro"] == 2:
                P_sec = sum(_energy_integral(r["E_sec"], y) for y in r["sec"].values())
                P_pri = sum(_energy_integral(r["E_prim"], y) for n, y in r["prim"].items() if n != "graviton")
                kappa[i] = max(P_pri / P_sec, 1.0)
                S_gam[i] *= kappa[i]; S_ele[i] *= kappa[i]
            P_gam[i] = _energy_integral(E_OUT, S_gam[i])
            P_ele[i] = _energy_integral(E_OUT, S_ele[i])
            hadro[i] = r["hadro"]
        np.savez(path_sm, M=Ms, P_tot=P_tot, P_gam=P_gam, P_ele=P_ele, S_gam=S_gam, S_ele=S_ele,
                 E=E_OUT, hadro=hadro, kappa=kappa, **{f"Pprim_{k}": v for k, v in P_prim.items()})
        if verbose:
            print(f"[emission] SM table written: {path_sm}")
    for sp in cfg.dark:
        sp = sp if isinstance(sp, DarkSpecies) else DarkSpecies(**sp)
        key = f"emission_dark_s{sp.spin}_m{sp.mass_GeV:.3e}.npz"
        path = os.path.join(cfg.work_dir, key)
        if os.path.exists(path):
            continue
        with ProcessPoolExecutor(cfg.n_workers) as ex:
            runs = list(ex.map(_bh_dark_job, [(cfg, M, sp.spin, sp.mass_GeV) for M in Ms]))
        P1 = np.zeros(len(Ms)); S1 = np.zeros((len(Ms), E_OUT.size))
        for i, r in enumerate(runs):
            y = r["prim"]["DM"]
            P1[i] = _energy_integral(r["E_prim"], y)
            S1[i] = _resample(r["E_prim"], y, E_OUT)
        np.savez(path, M=Ms, P_1dof=P1, S_1dof=S1, E=E_OUT, spin=sp.spin, mass=sp.mass_GeV)
        if verbose:
            print(f"[emission] dark table written: {path}")


def check_against_fM(cfg: Config):
    """Validation: total SM power from the BlackHawk spectra vs BlackHawk's own f(M) table
    (src/tables/fM_tables/fM.txt, a*=0): dM/dt = -f(M)/M^2 in GeV units."""
    tab = np.load(os.path.join(cfg.work_dir, "emission_SM.npz"))
    fn = "fM.txt" if cfg.grav else "fM_nograv.txt"
    with open(os.path.join(cfg.blackhawk_dir, "src/tables/fM_tables", fn)) as fh:
        fh.readline()
        rows = np.loadtxt(fh)
    MfG, f0 = rows[:, 0], rows[:, 1]
    Mg = tab["M"]
    P_fM = np.interp(np.log(Mg * GEV_PER_G), np.log(MfG), f0) / (Mg * GEV_PER_G) ** 2 * TIME_CONV  # GeV/s
    return Mg, tab["P_tot"] / P_fM


# ----------------------------------------------------------------------------------------
# helpers to evaluate the tables at arbitrary mass (log interpolation at fixed E*M)
# ----------------------------------------------------------------------------------------
class SpectrumTable:
    """Interpolates per-BH spectra S(M, E) in log M at fixed x = E*M (spectra scale with T ~ 1/M)."""

    def __init__(self, M, E, S):
        self.lM = np.log(M); self.E = E
        self.lx = np.log(E)[None, :] + self.lM[:, None]
        self.S = np.where(S > 0, S, 0.0)

    def __call__(self, M):
        lM = math.log(M)
        i = int(np.clip(np.searchsorted(self.lM, lM) - 1, 0, len(self.lM) - 2))
        w = (lM - self.lM[i]) / (self.lM[i + 1] - self.lM[i])
        lx_new = np.log(self.E) + lM
        out = []
        for k in (i, i + 1):
            y = self.S[k]
            g = y > 0
            v = np.zeros_like(self.E)
            if g.sum() > 1:
                # spectra of the neighbour at the same x=E*M, rescaled by (M_k/M)^-? : dN/dE dt ~ g(x)
                # (dN/dE dt is a function of x only for massless species), so compare at equal x
                v_ = np.interp(lx_new, self.lx[k][g], np.log(y[g]), left=-np.inf, right=-np.inf)
                v = np.exp(v_)
            out.append(v)
        lo, hi = out
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where((lo > 0) & (hi > 0), np.exp((1 - w) * np.log(np.where(lo > 0, lo, 1)) +
                                                        w * np.log(np.where(hi > 0, hi, 1))),
                           (1 - w) * lo + w * hi)
        return res


class EmissionModel:
    """Per-BH emission for the SM plus a list of dark species, as functions of the current mass."""

    def __init__(self, cfg: Config, dark: list[DarkSpecies]):
        sm = np.load(os.path.join(cfg.work_dir, "emission_SM.npz"))
        self.M = sm["M"]; self.E = sm["E"]
        self._lPsm = interp1d(np.log(self.M), np.log(sm["P_tot"]), fill_value="extrapolate")
        self.gam = SpectrumTable(self.M, self.E, sm["S_gam"])
        self.ele = SpectrumTable(self.M, self.E, sm["S_ele"])
        self.dark = []
        for sp in dark:
            d = np.load(os.path.join(cfg.work_dir, f"emission_dark_s{sp.spin}_m{sp.mass_GeV:.3e}.npz"))
            P1 = np.where(d["P_1dof"] > 0, d["P_1dof"], 1e-300)
            self.dark.append((sp, interp1d(np.log(self.M), np.log(P1), fill_value="extrapolate"),
                              SpectrumTable(self.M, self.E, d["S_1dof"])))

    def P_sm(self, M):
        return np.exp(self._lPsm(np.log(M)))

    def P_dark(self, M):
        return sum(sp.dof * np.exp(f(np.log(M))) for sp, f, _ in self.dark)

    def P_tot(self, M):
        return self.P_sm(M) + self.P_dark(M)


# ----------------------------------------------------------------------------------------
# STAGE 2 — mass evolution
# ----------------------------------------------------------------------------------------
def mass_history(em: EmissionModel, Mi: float, t_max: float, n_t=600):
    """dM/dt = -P_tot(M)/c^2.  Returns emission-time grid t [s] (log spaced, ending at the
    evaporation time or t_max) and M(t) [g]."""
    Mstop = max(em.M[0], 1e-6 * Mi)

    def rhs(t, y):
        M = max(y[0], Mstop)
        return [-em.P_tot(M) / GEV_PER_G]

    ev = lambda t, y: y[0] - Mstop
    ev.terminal = True
    tau_est = Mi / (em.P_tot(Mi) / GEV_PER_G) / 3
    sol = solve_ivp(rhs, (0, t_max), [Mi], events=ev, rtol=1e-9, atol=1e-6 * Mstop,
                    dense_output=True, first_step=min(1e-6 * tau_est, 1.0))
    t_end = sol.t[-1]
    # grid: log in t, densified toward the end (log in t_end - t)
    t1 = np.logspace(np.log10(min(1.0, 1e-6 * t_end)), np.log10(0.9 * t_end), n_t // 2)
    t2 = t_end - np.logspace(np.log10(0.1 * t_end), np.log10(max(1e-14 * t_end, 1e-6)), n_t // 2)
    t = np.unique(np.concatenate([t1, t2]))
    M = np.clip(sol.sol(t)[0], Mstop, None)
    evaporated = sol.status == 1
    return t, M, t_end, evaporated


# ----------------------------------------------------------------------------------------
# STAGE 3 — injection spectra including decays of unstable dark states
# ----------------------------------------------------------------------------------------
def _box_matrix(edges, Ep, m, Estar, pstar, ndaughter):
    """B[j, b]: number of daughters in energy bin b per parent of total energy Ep[j]
    (isotropic two-body decay -> flat lab-frame spectrum between gamma(E*-beta p*) and gamma(E*+beta p*))."""
    gam = np.maximum(Ep / m, 1.0)
    beta = np.sqrt(np.clip(1 - 1 / gam ** 2, 0, 1))
    lo = gam * (Estar - beta * pstar); hi = gam * (Estar + beta * pstar)
    width = np.maximum(hi - lo, 1e-12 * Estar)
    ov = np.clip(np.minimum(hi[:, None], edges[None, 1:]) - np.maximum(lo[:, None], edges[None, :-1]), 0, None)
    return ndaughter * ov / width[:, None]


def _decay_products(sp, t, a, S, alive, edges, dE):
    """Visible daughters of an unstable dark species emitted with per-BH spectrum S[i, j]
    (dN/dE dt, energy E_OUT[j]) at times t[i].  The parent momentum redshifts, p = p_e a_e / a(t),
    so the decay probability uses the proper time tau = int m/E(t) dt.  Returns photon and e+-
    dN/dE dt per BH on the same (t, E_OUT) grid."""
    m = sp.mass_GeV
    Gam = sp.width_GeV() / HBAR_GEV_S
    nt, nE = S.shape
    dt = np.gradient(t)
    p_em = np.sqrt(np.clip(E_OUT ** 2 - m ** 2, 0, None))
    Hpar = np.zeros((nt, nE))                       # parents decaying in bin k, binned by current energy
    for i in np.nonzero(alive)[0]:
        Nij = S[i] * dE * dt[i]
        jv = np.nonzero((Nij > 0) & (p_em > 0))[0]
        if jv.size == 0:
            continue
        jv = jv[Nij[jv] > 1e-12 * Nij[jv].max()]
        ks = np.arange(i, nt)
        p = p_em[None, jv] * (a[i] / a[ks])[:, None]
        Et = np.sqrt(p ** 2 + m ** 2)
        tau = cumulative_trapezoid(m / Et, t[ks], axis=0, initial=0)
        surv = np.exp(-Gam * tau)
        dec = -np.diff(surv, axis=0, prepend=np.ones((1, jv.size)))
        w = dec * Nij[None, jv]
        b = np.clip(np.searchsorted(edges, Et) - 1, 0, nE - 1)
        np.add.at(Hpar, (np.repeat(ks, jv.size), b.ravel()), w.ravel())
    if sp.kind == "alp_gg":
        B = _box_matrix(edges, np.maximum(E_OUT, m), m, m / 2, m / 2, 2)
        return (Hpar @ B) / dE[None, :] / dt[:, None], np.zeros_like(S)
    pstar = math.sqrt(max(m * m / 4 - M_E ** 2, 0.0))
    B = _box_matrix(edges, np.maximum(E_OUT, m), m, m / 2, pstar, 2)
    return np.zeros_like(S), (Hpar @ B) / dE[None, :] / dt[:, None]


def injection_history(cfg: Config, bg: Background, em: EmissionModel, Mi: float, n_t=600):
    """Per-BH visible injection rate on a time grid.

    Returns dict with
      t [s], z, M [g],
      gam [n_t, nE] photon dN/dE dt [GeV^-1 s^-1 per BH] (secondary SM + dark decays),
      ele [n_t, nE] e+- dN/dE dt (total energy E), P_vis [GeV/s per BH], P_dark_inv [GeV/s per BH],
      P_tot [GeV/s per BH]
    The time grid extends beyond evaporation (decays can be delayed) up to today.
    """
    t_em, M_em, t_ev, evaporated = mass_history(em, Mi, bg.t0, n_t)
    # global grid = emission grid + tail to today
    t_tail = np.logspace(np.log10(t_ev * (1 + 1e-12)), np.log10(bg.t0), 200) if t_ev < bg.t0 else []
    t = np.unique(np.concatenate([t_em, t_tail]))
    M = np.interp(t, t_em, M_em, right=0.0)
    alive = (t < t_ev) & (M > 0)
    nE = E_OUT.size
    gam = np.zeros((t.size, nE)); ele = np.zeros_like(gam)
    P_inv = np.zeros(t.size)
    for i in np.nonzero(alive)[0]:
        gam[i] = em.gam(M[i]); ele[i] = em.ele(M[i])
    # dark species
    edges = np.sqrt(E_OUT[1:] * E_OUT[:-1])
    edges = np.concatenate([[E_OUT[0] ** 2 / edges[0]], edges, [E_OUT[-1] ** 2 / edges[-1]]])
    dE = np.diff(edges)
    a = bg.a_of_t(t)
    for sp, lP, tab in em.dark:
        Gam_rest = sp.width_GeV() / HBAR_GEV_S         # rest-frame width [1/s]
        S = np.zeros((t.size, nE))
        for i in np.nonzero(alive)[0]:
            S[i] = sp.dof * tab(M[i])
        if sp.kind == "invisible" or Gam_rest == 0:
            if sp.mass_GeV == 0.0:                     # massless -> dark radiation (Delta N_eff)
                P_inv += _trapz(E_OUT[None, :] * S, E_OUT, axis=1)
            continue
        dg, de = _decay_products(sp, t, a, S, alive, edges, dE)
        gam += dg; ele += de
    P_vis = np.array([_energy_integral(E_OUT, gam[i]) + _energy_integral(E_OUT, ele[i]) for i in range(t.size)])
    P_tot = np.where(alive, em.P_tot(np.where(M > 0, M, Mi)), 0.0)
    # cumulative (time-integrated) quantities, used for energy-conserving bin averages downstream
    cum = lambda y: cumulative_trapezoid(y, t, axis=0, initial=0)
    return dict(t=t, z=bg.z_of_t(t), M=M, gam=gam, ele=ele, P_vis=P_vis, P_dark_inv=P_inv,
                P_tot=P_tot, t_ev=t_ev, evaporated=evaporated, Mi=Mi, E=E_OUT,
                C_gam=cum(gam), C_ele=cum(ele), C_vis=cum(P_vis))


def bin_average(inj, key, t1, t2):
    """Average of inj[key] over [t1, t2] from its cumulative integral (energy conserving even
    when the rate is a narrow spike, e.g. the last stage of evaporation).  t1, t2 may be arrays."""
    C = inj["C_" + key]; t = inj["t"]
    t1 = np.atleast_1d(t1); t2 = np.atleast_1d(t2)
    def at(tq):
        tq = np.clip(tq, t[0], t[-1])
        i = np.clip(np.searchsorted(t, tq) - 1, 0, t.size - 2)
        w = ((tq - t[i]) / (t[i + 1] - t[i]))
        w = w.reshape(w.shape + (1,) * (C.ndim - 1))
        return C[i] * (1 - w) + C[i + 1] * w
    dt = np.maximum(t2 - t1, 1e-300).reshape(t1.shape + (1,) * (C.ndim - 1))
    return (at(t2) - at(t1)) / dt


def delta_Neff_dark_radiation(bg: Background, inj: dict, f_pbh: float):
    """Delta N_eff today from the invisible dark power (treated as radiation, redshifting as 1/a)."""
    t, P = inj["t"], inj["P_dark_inv"]
    a = bg.a_of_t(t)
    E_per_BH_today = _trapz(P * a, t)                                   # GeV (a0 = 1)
    n0 = f_pbh * bg.rho_cdm0_g / inj["Mi"]                                # BH per cm^3 today
    rho_dr = n0 * E_per_BH_today                                          # GeV/cm^3
    rho_nu1 = bg.rho_g0_GeV * 7 / 8 * (4 / 11) ** (4 / 3)
    return rho_dr / rho_nu1


# ----------------------------------------------------------------------------------------
# STAGE 4 — energy deposition
# ----------------------------------------------------------------------------------------
_DH_CACHE: dict = {}


def dh_preload(cfg: Config):
    """Import DarkHistory and load its tables once; later evolve() calls (and forked workers) reuse them."""
    if cfg.dh_data_dir:
        os.environ["DH_DATA_DIR"] = os.path.abspath(cfg.dh_data_dir)
    import darkhistory.config as dhc
    import darkhistory.main as dhm
    if cfg.dh_data_dir:
        dhc.data_path_default = os.path.abspath(cfg.dh_data_dir)
    if not getattr(dhm, "_pbh_cached", False):
        orig = dhc.load_data

        def cached(kind, prefix=None):
            if kind not in _DH_CACHE:
                _DH_CACHE[kind] = orig(kind, prefix)
            return _DH_CACHE[kind]
        dhm.load_data = cached
        dhm._pbh_cached = True
    for kind in ("binning",) + (("dep_tf", "ics_tf") if cfg.dh_tf_mode == "table" else ()):
        dhm.load_data(kind)
    return dhm


def deposition_darkhistory(cfg: Config, bg: Background, inj: dict, start_rs=3000.0, end_rs=5.0,
                           f_pbh=1.0, backreaction=False):
    """Run DarkHistory with the time-dependent injection of one PBH population.

    Returns dict(rs, P={'heat','lya','ionH','ionHe','lowE'}, f (same keys), Pinj, x, Tm).
    P[c] is the power deposited in channel c at that redshift [GeV/s per BH]; it includes energy
    injected EARLIER and deposited later, so it does not vanish when the holes are gone.  f = P/Pinj
    is only meaningful while the holes inject.  Both are amplitude
    independent because backreaction=False (f_c is computed on the standard history; CLASS
    then solves recombination with the deposited energy)."""
    dhm = dh_preload(cfg)
    evolve = dhm.evolve
    from darkhistory.spec.spectrum import Spectrum
    binning = dhm.load_data("binning")
    photeng, eleceng = binning["phot"], binning["elec"]                  # eV; eleceng = kinetic
    t, inj_gam, inj_ele = inj["t"], inj["gam"], inj["ele"]
    Eg_eV = E_OUT * 1e9                                                   # spectra: dN/dE per eV per s per BH
    Eek_eV = np.clip(E_OUT - M_E, 1e-30, None) * 1e9                     # kinetic energies
    # DarkHistory divides by the injected power, so it must never be exactly zero.  Below P_floor
    # (1e-10 of the lifetime-averaged visible power) a fixed spectrum with power P_floor is injected.
    t_mid = 0.5 * min(inj["t_ev"], bg.t0)
    i_mid = int(np.argmin(np.abs(t - t_mid)))
    # placeholder tied to the energy injected AFTER z = 3000: it stays below ~2e-5 of that energy at all times
    t_start = bg.t_of_z(2999.0)
    P_floor = 1e-10 * (inj["C_vis"][-1] - np.interp(t_start, t, inj["C_vis"])) / max(min(inj["t_ev"], bg.t0), t_start)
    c_floor = P_floor / inj["P_vis"][i_mid]

    def step(rs):
        return bg.t_of_z(rs - 1), bg.t_of_z(rs * np.exp(-0.001 * cfg.dh_coarsen) - 1)

    def spec_at(rs, which):
        # average over DarkHistory's step: energy conserving
        t1, t2 = step(rs)
        arr = inj_gam if which == "phot" else inj_ele
        if bin_average(inj, "vis", t1, t2)[0] <= P_floor:
            y = c_floor * arr[i_mid]
        else:
            y = np.clip(bin_average(inj, "gam" if which == "phot" else "ele", t1, t2)[0], 0, None)
        if which == "phot":
            return Spectrum(photeng, _resample(Eg_eV, y / 1e9, photeng), rs=rs, spec_type="dNdE")
        g = Eek_eV > 1e-20
        return Spectrum(eleceng, _resample(Eek_eV[g], y[g] / 1e9, eleceng), rs=rs, spec_type="dNdE")

    n_coeff = f_pbh * bg.rho_cdm0_g / inj["Mi"]                          # BH per cm^3 today

    def in_spec_phot(rs, state=None):
        return spec_at(rs, "phot")

    def in_spec_elec(rs, state=None):
        return spec_at(rs, "elec")

    def eng_per_bh(rs):
        """injected visible power [eV/s per BH]: photons + total (kinetic + rest) energy of e+-; the
        rest energy reappears in DarkHistory as positronium annihilation photons."""
        return max(float(bin_average(inj, "vis", *step(rs))[0]), P_floor) * EV_PER_GEV

    def rate_func_N(rs, state=None):
        return n_coeff * rs ** 3                                          # events (BH-seconds)/cm^3/s

    def rate_func_eng(rs, state=None):
        return n_coeff * rs ** 3 * eng_per_bh(rs)

    out = evolve(in_spec_elec=in_spec_elec, in_spec_phot=in_spec_phot,
                 rate_func_N=rate_func_N, rate_func_eng=rate_func_eng,
                 start_rs=start_rs, end_rs=end_rs, coarsen_factor=cfg.dh_coarsen,
                 backreaction=backreaction, use_tqdm=False,
                 tf_mode=cfg.dh_tf_mode, clean_up_tf=False)
    f = out["f"]
    tot = lambda k: np.asarray(f["low"][k]) + np.asarray(f["high"][k])
    rs_out = np.asarray(out["rs"])
    Pinj = np.array([eng_per_bh(r) for r in rs_out]) / EV_PER_GEV          # GeV/s per BH
    fd = dict(heat=tot("heat"), lya=tot("exc"), ionH=tot("H ion"), ionHe=tot("He ion"), lowE=tot("cont"))
    return dict(rs=rs_out, x=np.asarray(out["x"]), Tm=np.asarray(out["Tm"]), Pinj=Pinj, f=fd,
                P={k: v * Pinj for k, v in fd.items()})


# ----------------------------------------------------------------------------------------
# STAGE 5 — CLASS interface
# ----------------------------------------------------------------------------------------
def write_class_tables(cfg: Config, bg: Background, inj: dict, dep: dict | None, tag: str):
    """Write f_eff(z) and chi(z) for CLASS.

    With DM_decay_fraction = f_PBH and DM_decay_Gamma = gamma_ref (exp(-Gamma t) ~ 1), CLASS
    deposits   f_PBH * rho_cdm(z) * gamma_ref * f_eff(z) * chi_c(z)   [J m^-3 s^-1],
    which equals the true deposited power  n_PBH(z) * P_dep,c(z)  when
        f_eff(z) = P_dep,tot(z) / (M_i c^2) / gamma_ref ,  chi_c = P_dep,c / P_dep,tot .
    Above the DarkHistory range (z > 2999) and when dep is None ('onthespot'), all visible
    energy is deposited (f_c = 1) and chi is left to CLASS (chi_type must then be a CLASS
    approximation; above z = 2000 CLASS puts everything into heat anyway).
    Returns dict of CLASS parameters to pass (paths relative to class_dir)."""
    z = np.concatenate([[0.0], np.logspace(-3, np.log10(cfg.z_table_max), 6000)])
    tz = bg.t_of_z(z)
    # bin edges in time (z decreasing -> t increasing); energy-conserving average over each bin
    te = np.sqrt(tz[1:] * tz[:-1])
    t_lo = np.concatenate([[tz[0] * 1.001], te]); t_hi = np.concatenate([te, [tz[-1] * 0.999]])
    lo, hi = np.minimum(t_lo, t_hi), np.maximum(t_lo, t_hi)
    Pvis = np.clip(bin_average(inj, "vis", lo, hi), 0, None)
    Pvis = np.where(tz < inj["t"][0], inj["P_vis"][0], Pvis)
    # CLASS splines f_eff(z): a sharp end of evaporation makes the spline ring (negative heating).
    # Smooth the energy per bin over a few cells (Delta ln z ~ 0.01, irrelevant for the CMB),
    # conserving the injected energy.
    from scipy.ndimage import gaussian_filter1d
    Ebin = Pvis * (hi - lo)
    Pvis = np.clip(gaussian_filter1d(Ebin, cfg.smooth_cells, mode="nearest") / (hi - lo), 0, None)
    Mi_GeV = inj["Mi"] * GEV_PER_G
    chi = None
    if dep is None:
        Pdep = Pvis
    else:
        # Use the DEPOSITED POWER from DarkHistory, not f_c(z) * P_vis(z): after evaporation P_vis = 0
        # while energy injected earlier is still being deposited.
        zdh = dep["rs"] - 1
        o = np.argsort(zdh); zdh = zdh[o]
        chans = ("heat", "lya", "ionH", "ionHe", "lowE")
        Pc = np.array([np.clip(np.interp(z, zdh, dep["P"][k][o]), 0, None) for k in chans]).T
        Ptot = Pc.sum(1)
        above = z > zdh.max()
        Pdep = np.where(above, Pvis, Ptot)
        chi = Pc / np.maximum(Ptot, 1e-300)[:, None]
        chi[Ptot <= 0] = (1, 0, 0, 0, 0)
        chi[above] = (1, 0, 0, 0, 0)
    feff = Pdep / Mi_GeV / cfg.gamma_ref
    d = os.path.join(cfg.class_dir, "external", "heating", "pbhrecast_v8")
    os.makedirs(d, exist_ok=True)
    f_rel = f"/external/heating/pbhrecast_v8/feff_{tag}.dat"
    with open(cfg.class_dir + f_rel, "w") as fh:
        fh.write(f"# pbhrecast f_eff(z) for {tag}; DM_decay_Gamma = {cfg.gamma_ref}\n{z.size}\n")
        np.savetxt(fh, np.c_[z, feff], fmt="%.8e")
    params = dict(DM_decay_fraction=1.0, DM_decay_Gamma=cfg.gamma_ref,
                  f_eff_type="from_file", f_eff_file=f_rel)
    if chi is not None:
        c_rel = f"/external/heating/pbhrecast_v8/chi_{tag}.dat"
        with open(cfg.class_dir + c_rel, "w") as fh:
            fh.write(f"# pbhrecast chi(z): z heat lya ionH ionHe lowE\n{z.size}\n")
            np.savetxt(fh, np.c_[z, chi], fmt="%.8e")
        params.update(chi_type="from_z_file", chi_file=c_rel)
    else:
        params.update(chi_type="Galli_2013_file")
    return params


def class_base_params(cfg: Config, lmax=2600):
    return dict(output="tCl,pCl,lCl", lensing="yes", l_max_scalars=lmax, h=cfg.h,
                omega_b=cfg.omega_b, omega_cdm=cfg.omega_cdm, A_s=cfg.A_s, n_s=cfg.n_s,
                tau_reio=cfg.tau_reio, T_cmb=cfg.T_cmb, N_ur=cfg.N_eff)


CLASS_TOLERANCES = (1e-5, 3e-5, 1e-4)
CLASS_TIMEOUT_S = 120


def run_class(cfg: Config, params: dict, tag: str, keep=False):
    """Run the CLASS executable on an .ini file; returns dict with 'cl' (l, TT, EE, TE in muK^2),
    'thermo' (z, x_e, Tb), and parsed distortion amplitudes when requested."""
    d = os.path.abspath(os.path.join(cfg.work_dir, "class_runs", tag))
    os.makedirs(d, exist_ok=True)
    p = dict(root=d + "/", overwrite_root="yes", write_thermodynamics="yes", headers="yes")
    p.update(params)
    ini = os.path.join(d, "run.ini")
    with open(ini, "w") as fh:
        fh.write("\n".join(f"{k} = {v}" for k, v in p.items()) + "\n")
    # CLASS's recombination solver can fail or run forever for some injection histories at its default tolerance
    # (1e-7).  Try increasingly relaxed tolerances, each with a time limit.  1e-5 changes C_l by ~1e-5, 1e-4 by ~1e-3.
    msg = ""
    for tol in CLASS_TOLERANCES:
        with open(ini, "w") as fh:
            fh.write("\n".join(f"{k} = {v}" for k, v in {"tol_thermo_integration": tol, **p}.items()) + "\n")
        try:
            r = subprocess.run(["./class", ini], cwd=cfg.class_dir, capture_output=True, text=True, timeout=CLASS_TIMEOUT_S,
                               env={**os.environ, "OMP_NUM_THREADS": str(cfg.class_threads)})
        except subprocess.TimeoutExpired:
            msg = f"no answer after {CLASS_TIMEOUT_S} s"; continue
        if r.returncode == 0:
            break
        msg = r.stdout[-1500:] + "\n" + r.stderr[-800:]
    else:
        raise RuntimeError(f"CLASS failed ({tag}):\n{msg}")
    out = {"stdout": r.stdout}
    f = glob.glob(d + "/*cl_lensed.dat") or glob.glob(d + "/*cl.dat")
    if f:
        c = np.loadtxt(f[0])
        T2 = (cfg.T_cmb * 1e6) ** 2
        if c.shape[1] >= 4:
            out["cl"] = np.c_[c[:, 0], c[:, 1] * T2, c[:, 2] * T2, c[:, 3] * T2]
    g = glob.glob(d + "/*thermodynamics.dat")
    if g:
        th = np.loadtxt(g[0])
        out["thermo"] = np.c_[th[:, 1], th[:, 3], th[:, 7]]
    s = glob.glob(d + "/*sd_distortions.dat")
    if s:
        out["sd_file"] = s[0]
    mt = re.search(r"reionization with optical depth = ([-+0-9.eE]+)", r.stdout)
    if mt:
        out["tau_reio"] = float(mt.group(1))
    mz = re.search(r"reionization at z = ([-+0-9.eE]+)", r.stdout)
    if mz:
        out["z_reio"] = float(mz.group(1))
    m = re.findall(r"(mu|y)-parameter\s*=\s*([-+0-9.eE]+)", r.stdout)
    if m:
        out["sd"] = {k: float(v.rstrip(".")) for k, v in m}
    if not keep:
        for fn in glob.glob(d + "/*.dat"):
            if not fn.endswith(("cl_lensed.dat", "thermodynamics.dat", "sd_distortions.dat", "sd_heating.dat")):
                os.remove(fn)
    return out


# ----------------------------------------------------------------------------------------
# STAGE 6a — linearised Planck-2018 plik-lite limit (fast)
# ----------------------------------------------------------------------------------------
class PlanckLite:
    """Planck 2018 plik-lite TTTEEE (l >= 30) + 2 low-l TT bins (planck-lite-py) + Gaussian tau prior
    (0.0544 +/- 0.0073, Planck 2018 lowE)."""

    def __init__(self, cfg: Config, tau_prior=(0.0544, 0.0073)):
        import sys
        sys.path.insert(0, os.path.abspath(cfg.planck_lite_dir))
        from planck_lite_py import PlanckLitePy
        self.like = PlanckLitePy(data_directory=os.path.join(cfg.planck_lite_dir, "data"), year=2018,
                                 spectra="TTTEEE", use_low_ell_bins=True)
        self.tau_prior = tau_prior

    def binned(self, cl):
        """model data vector (binned C_l) exactly as planck-lite-py builds it."""
        L = self.like
        l = cl[:, 0].astype(int); ellmin = l[0]
        fac = l * (l + 1) / (2 * np.pi)
        Ctt, Cee, Cte = cl[:, 1] / fac, cl[:, 2] / fac, cl[:, 3] / fac
        X = np.zeros(L.nbin_tot)
        for i in range(L.nbintt):
            sl = slice(L.blmin_TT[i] + L.plmin_TT - ellmin, L.blmax_TT[i] + L.plmin_TT + 1 - ellmin)
            X[i] = np.sum(Ctt[sl] * L.bin_w_TT[L.blmin_TT[i]:L.blmax_TT[i] + 1])
        for blk, C in ((0, Cte), (1, Cee)):
            off = L.nbintt + blk * L.nbinte
            for i in range(L.nbinte):
                sl = slice(L.blmin[i] + L.plmin - ellmin, L.blmax[i] + L.plmin + 1 - ellmin)
                X[off + i] = np.sum(C[sl] * L.bin_w[L.blmin[i]:L.blmax[i] + 1])
        return X / L.calPlanck ** 2

    def chi2(self, cl, tau):
        d = self.binned(cl) - self.like.X_data
        return float(d @ self.like.fisher @ d) + ((tau - self.tau_prior[0]) / self.tau_prior[1]) ** 2


LCDM_STEPS = dict(omega_b=0.0002, omega_cdm=0.002, h=0.005, A_s=0.03e-9, n_s=0.005, tau_reio=0.007)


def _lcdm_profile_chi2(pl, A, X0, Xmodel, cfg, dtau=0.0):
    """chi^2 of model Xmodel after minimising over LCDM parameters in the linear approximation
    D = Xmodel + A dtheta (Gaussian tau prior included)."""
    Finv = pl.like.fisher
    r = pl.like.X_data - Xmodel
    keys = list(LCDM_STEPS); it = keys.index("tau_reio")
    F = A.T @ Finv @ A; F[it, it] += 1 / pl.tau_prior[1] ** 2
    pull = (pl.tau_prior[0] - cfg.tau_reio - dtau)        # prior acts on the TOTAL optical depth
    b = A.T @ Finv @ r; b[it] += pull / pl.tau_prior[1] ** 2
    return float(r @ Finv @ r + (pull / pl.tau_prior[1]) ** 2 - b @ np.linalg.solve(F, b))


def planck_lite_limit(cfg: Config, pl: PlanckLite, inj_params: dict, tag: str, f_ref=None, cl0=None,
                      derivs_lcdm=None, n_grid=11):
    """95% upper limit on f_PBH from Planck 2018 plik-lite (+low-l TT bins, tau prior).

    LCDM parameters enter linearly (profiled analytically about the Planck best fit); the PBH
    response is computed with CLASS on a grid of f_PBH (no linearity assumed in f).  Posterior:
    flat prior on f >= 0, exp(-chi2_profile/2).  Returns dict(f95, chi2_lcdm, n_class_runs, status, grid_f, grid_dchi2),
    where status = 'ok', 'no_sensitivity' (response below CLASS's numerical noise up to f = 1)
    or 'upper_edge' (posterior not closed on the grid)."""
    base = class_base_params(cfg)
    if cl0 is None:
        cl0 = run_class(cfg, base, "lcdm")["cl"]
    X0 = pl.binned(cl0)
    keys = list(LCDM_STEPS)
    if derivs_lcdm is None:
        derivs_lcdm = {}
        for k, s in LCDM_STEPS.items():
            up = dict(base); dn = dict(base); up[k] = base[k] + s; dn[k] = base[k] - s
            derivs_lcdm[k] = (pl.binned(run_class(cfg, up, f"d_{k}_up")["cl"]) -
                              pl.binned(run_class(cfg, dn, f"d_{k}_dn")["cl"])) / (2 * s)
    A = np.column_stack([derivs_lcdm[k] for k in keys])
    chi0 = _lcdm_profile_chi2(pl, A, X0, X0, cfg)
    cache = {0.0: chi0}
    runs = 0

    # PBH runs keep the reionisation redshift of the base model fixed (not tau): the PBH-induced
    # optical depth is then added to tau and enters the tau prior (and CLASS never fails to find z_reio)
    z_reio0 = run_class(cfg, {**base, "thermodynamics_verbose": 1}, f"lcdm_zreio_{tag}")["z_reio"]

    def chi(f):
        nonlocal runs
        if f in cache:
            return cache[f]
        p = dict(base); p.update(inj_params); p["DM_decay_fraction"] = f
        p.pop("tau_reio"); p["z_reio"] = z_reio0; p["thermodynamics_verbose"] = 1
        try:
            o = run_class(cfg, p, f"pbh_{tag}_{f:.3e}")
            X = pl.binned(o["cl"])
            c = _lcdm_profile_chi2(pl, A, X0, X, cfg, dtau=o.get("tau_reio", cfg.tau_reio) - cfg.tau_reio)
        except RuntimeError:
            c = np.inf                                     # CLASS cannot even solve the history: excluded
        runs += 1
        cache[f] = c
        return c

    # 1) locate the scale: increase f until delta chi^2 exceeds ~4
    f = f_ref or 1e-12
    while f <= 1.0 and chi(f) - chi0 < 4.0:
        f *= 10
    if f > 1.0:
        return dict(f95=np.inf, chi2_lcdm=chi0, n_class_runs=runs, status="no_sensitivity", grid_f=[], grid_dchi2=[]), cl0, derivs_lcdm
    # 2) grid around that scale
    fs = np.unique(np.concatenate([[0.0], f * np.logspace(-2, 0.7, n_grid)]))
    c = np.array([chi(x) for x in fs])
    while np.isfinite(c[-1]) and c[-1] - c.min() < 9.0 and fs[-1] < 1.0:
        fs = np.append(fs, fs[-1] * 3); c = np.append(c, chi(fs[-1]))
    # 3) posterior on a dense grid (interpolate chi^2 in f)
    good = np.isfinite(c)
    fd = np.linspace(0, fs[good].max(), 4000)
    cd = np.interp(fd, fs[good], c[good])
    post = np.exp(-(cd - cd.min()) / 2)
    cdf = cumulative_trapezoid(post, fd, initial=0); cdf /= cdf[-1]
    f95 = float(np.interp(0.95, cdf, fd))
    status = "ok" if (c[good][-1] - c.min()) > 6 else "upper_edge"
    if not np.all(np.isfinite(c)):
        status += "+class_failure_at_large_f"
    return dict(f95=f95, chi2_lcdm=chi0, n_class_runs=runs, status=status,
                grid_f=fs.tolist(), grid_dchi2=(c - chi0).tolist()), cl0, derivs_lcdm


# ----------------------------------------------------------------------------------------
# STAGE 6b — Cobaya MCMC configuration (full Planck 2018 likelihoods)
# ----------------------------------------------------------------------------------------
def cobaya_yaml(cfg: Config, inj_params: dict, tag: str, f_max: float, packages_path="cobaya_packages"):
    """Cobaya input dict: Planck 2018 TTTEEE plik (native lite or full), lowl TT, lowl EE, lensing;
    LCDM + f_PBH (flat prior on [0, f_max]); CLASS from cfg.class_dir (so the injection tables
    written under class_dir/external/heating/pbhrecast are found)."""
    extra = dict(N_ur=cfg.N_eff, lensing="yes", l_max_scalars=2600)
    extra.update({k: v for k, v in inj_params.items() if k != "DM_decay_fraction"})
    info = {
        "theory": {"classy": {"path": os.path.abspath(cfg.class_dir), "extra_args": extra}},
        "likelihood": {"planck_2018_lowl.TT": None, "planck_2018_lowl.EE": None,
                       "planck_2018_highl_plik.TTTEEE": None, "planck_2018_lensing.clik": None},
        "params": {
            "logA": {"prior": {"min": 1.61, "max": 3.91}, "ref": {"dist": "norm", "loc": 3.05, "scale": 0.001},
                     "proposal": 0.001, "latex": r"\log(10^{10} A_\mathrm{s})", "drop": True},
            "A_s": {"value": "lambda logA: 1e-10*np.exp(logA)", "latex": r"A_\mathrm{s}"},
            "n_s": {"prior": {"min": 0.8, "max": 1.2}, "ref": {"dist": "norm", "loc": 0.965, "scale": 0.004},
                    "proposal": 0.002},
            "theta_s_100": {"prior": {"min": 0.5, "max": 10}, "ref": {"dist": "norm", "loc": 1.0416, "scale": 0.0004},
                            "proposal": 0.0002, "drop": True, "latex": r"100\theta_s"},
            "100*theta_s": {"value": "lambda theta_s_100: theta_s_100", "derived": False},
            "omega_b": {"prior": {"min": 0.005, "max": 0.1}, "ref": {"dist": "norm", "loc": 0.0224, "scale": 0.0001},
                        "proposal": 0.0001},
            "omega_cdm": {"prior": {"min": 0.001, "max": 0.99}, "ref": {"dist": "norm", "loc": 0.120, "scale": 0.001},
                          "proposal": 0.0005},
            "tau_reio": {"prior": {"min": 0.01, "max": 0.8}, "ref": {"dist": "norm", "loc": 0.055, "scale": 0.006},
                         "proposal": 0.003},
            "DM_decay_fraction": {"prior": {"min": 0.0, "max": float(f_max)},
                                  "ref": {"dist": "uniform", "min": 0.0, "max": float(f_max) / 10},
                                  "proposal": float(f_max) / 30, "latex": r"f_\mathrm{PBH}"},
            "H0": {"latex": "H_0"},
        },
        "sampler": {"mcmc": {"Rminus1_stop": 0.01, "max_tries": 10000, "drag": True,
                             "oversample_power": 0.4, "proposal_scale": 1.9}},
        "packages_path": packages_path,
        "output": os.path.abspath(os.path.join(cfg.work_dir, "chains", tag, "chain")),
    }
    return info


# ----------------------------------------------------------------------------------------
# STAGE 7 — spectral distortions (CLASS)
# ----------------------------------------------------------------------------------------
FIRAS = dict(mu=9.0e-5, y=1.5e-5)          # 95% CL (Fixsen et al. 1996)


def distortions(cfg: Config, inj_params: dict, tag: str, f_pbh=1.0):
    p = dict(class_base_params(cfg)); p.update(inj_params)
    p.update(output="tCl,Sd", lensing="no", DM_decay_fraction=f_pbh, sd_only_exotic="yes",
             write_distortions="yes", distortions_verbose=2)
    p.pop("l_max_scalars", None)
    out = run_class(cfg, p, f"sd_{tag}")
    return out.get("sd", {}), out.get("sd_file")


def mu_y_from_heating(cfg: Config, bg: Background, inj: dict, dep: dict | None, f_pbh=1.0):
    """Independent cross-check: mu and y from the heating rate with the standard approximate
    visibility/branching functions (Chluba 2013, Eq. (5) 'method B'):
       J_bb = exp(-(z/z_mu)^2.5), z_mu = 1.98e6;  J_y = (1 + ((1+z)/6e4)^2.58)^-1,  J_mu = 1 - J_y
       mu = 1.401 int J_bb J_mu dQ/rho ,  y = 1/4 int J_bb J_y dQ/rho  (z > 1e3)"""
    z = np.logspace(3, 7, 4000)
    tz = bg.t_of_z(z)
    P = np.interp(np.log(tz), np.log(inj["t"]), inj["P_vis"], left=inj["P_vis"][0], right=0.0)
    n = f_pbh * bg.rho_cdm0_g / inj["Mi"] * (1 + z) ** 3                  # BH per cm^3
    rho_g = bg.rho_g0_GeV * (1 + z) ** 4
    H = bg.H(1 / (1 + z))
    dQrho_dz = n * P / (rho_g * H * (1 + z))
    Jbb = np.exp(-(z / 1.98e6) ** 2.5)
    Jy = 1 / (1 + ((1 + z) / 6e4) ** 2.58)
    return dict(mu=1.401 * _trapz(Jbb * (1 - Jy) * dQrho_dz, z), y=0.25 * _trapz(Jbb * Jy * dQrho_dz, z))


# ----------------------------------------------------------------------------------------
# STAGE 8 — 21 cm (projection)
# ----------------------------------------------------------------------------------------
def T21_saturated(z, xHI, Tk, cfg: Config):
    """Global 21-cm brightness temperature [mK] for a spin temperature coupled to the gas
    (T_s = T_k, the maximal-coupling limit used for depth estimates)."""
    Tcmb = cfg.T_cmb * (1 + z)
    Om_h2 = cfg.omega_b + cfg.omega_cdm
    return 27.0 * xHI * (1 - Tcmb / Tk) * np.sqrt((1 + z) / 10 * 0.15 / Om_h2) * (cfg.omega_b / 0.023)


# ----------------------------------------------------------------------------------------
# beta' <-> f_PBH.  The pipeline works with f_PBH = Omega_PBH / Omega_cdm (the abundance the holes
# would have today had they not evaporated; CLASS's convention).  The conversion below is the
# beta'(M) = 7.06e-18 Omega_PBH (M/1e15 g)^{1/2} of Carr et al. (arXiv:2002.12778, Eqs. 6 and 8),
# with Omega_PBH = f_PBH * Omega_cdm.
# ----------------------------------------------------------------------------------------
def beta_prime_from_f(f, M_g, Omega_cdm=0.12 / 0.6736 ** 2):
    return 7.06e-18 * Omega_cdm * np.asarray(f) * np.sqrt(np.asarray(M_g) / 1e15)


# ========================================================================================
# DRIVERS — run every stage for a set of scenarios and initial masses (parallel)
# ========================================================================================
def all_species(scenarios: dict) -> list:
    seen, out = set(), []
    for lst in scenarios.values():
        for sp in lst:
            key = (sp.spin, sp.mass_GeV)
            if key not in seen:
                seen.add(key); out.append(sp)
    return out


def _tag(scen, Mi):
    return f"{scen}_M{Mi:.3e}".replace("+", "")


def _inj_path(cfg, scen, Mi):
    return os.path.join(cfg.work_dir, "injection", _tag(scen, Mi) + ".npz")


def _inj_job(args):
    cfg, scen, species, Mi = args
    bg = Background(cfg)
    em = EmissionModel(cfg, species)
    inj = injection_history(cfg, bg, em, Mi)
    p = _inj_path(cfg, scen, Mi)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, **{k: v for k, v in inj.items()})
    return scen, Mi, float(inj["t_ev"]), float(inj["C_vis"][-1] / (Mi * GEV_PER_G))


def load_injection(cfg, scen, Mi):
    d = dict(np.load(_inj_path(cfg, scen, Mi)))
    for k in ("t_ev", "evaporated", "Mi"):
        d[k] = d[k].item()
    return d


def run_injections(cfg: Config, scenarios: dict, masses=None):
    """Stages 2+3 for every (scenario, initial mass).  Returns a summary table (list of dicts)."""
    masses = masses if masses is not None else cfg.target_masses
    jobs = [(cfg, s, lst, float(M)) for s, lst in scenarios.items() for M in masses]
    with ProcessPoolExecutor(cfg.n_workers) as ex:
        rows = list(ex.map(_inj_job, jobs))
    return [dict(scenario=s, M=M, t_ev=t, visible_energy_fraction=v) for s, M, t, v in rows]


def _dep_job(args):
    cfg, scen, Mi = args
    bg = Background(cfg)
    inj = load_injection(cfg, scen, Mi)
    out = os.path.join(cfg.work_dir, "deposition", _tag(scen, Mi) + ".npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # holes (and their decaying daughters) that are gone before DarkHistory starts: nothing to compute
    late = inj["C_vis"][-1] - np.interp(bg.t_of_z(2999.0), inj["t"], inj["C_vis"])
    if late < 1e-14 * Mi * GEV_PER_G:
        np.savez(out, skipped=True)
        return out
    dep = deposition_darkhistory(cfg, bg, inj, f_pbh=1e-15)      # P_dep per hole does not depend on f_pbh; tiny value keeps DarkHistory's gas solver quiet
    np.savez(out, skipped=False, rs=dep["rs"], x=dep["x"], Tm=dep["Tm"], Pinj=dep["Pinj"],
             **{"f_" + k: v for k, v in dep["f"].items()}, **{"P_" + k: v for k, v in dep["P"].items()})
    return out


def load_deposition(cfg, scen, Mi):
    p = os.path.join(cfg.work_dir, "deposition", _tag(scen, Mi) + ".npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    if bool(d["skipped"]):
        return "skipped"
    ch = ("heat", "lya", "ionH", "ionHe", "lowE")
    return dict(rs=d["rs"], x=d["x"], Tm=d["Tm"], Pinj=d["Pinj"],
                f={k: d["f_" + k] for k in ch}, P={k: d["P_" + k] for k in ch})


def run_depositions(cfg: Config, scenarios: dict, masses=None, n_workers=None):
    """Stage 4 with DarkHistory.  In 'table' mode the ~13 GB of transfer functions are loaded once here
    and shared (copy-on-write) by the forked workers."""
    masses = masses if masses is not None else cfg.target_masses
    jobs = [(cfg, s, float(M)) for s in scenarios for M in masses]
    if cfg.dh_tf_mode == "table":
        dh_preload(cfg)
    with ProcessPoolExecutor(n_workers or cfg.dh_workers or cfg.n_workers) as ex:
        return list(ex.map(_dep_job, jobs))


def _cmb_job(args):
    cfg, scen, Mi, cl0, derivs = args
    bg = Background(cfg)
    inj = load_injection(cfg, scen, Mi)
    dep = load_deposition(cfg, scen, Mi) if cfg.deposition == "darkhistory" else None
    if cfg.deposition == "darkhistory" and dep is None:
        raise RuntimeError(f"no DarkHistory output for {scen} {Mi:.3e}: run run_depositions first "
                           f"or set cfg.deposition = 'onthespot'")
    # visible energy injected after z = 3000 (DarkHistory's start); earlier injection is treated on the spot,
    # which misses the part that is deposited after recombination: CMB limits need late_fraction ~ 1
    late_fraction = float(1 - np.interp(bg.t_of_z(2999.0), inj["t"], inj["C_vis"]) / inj["C_vis"][-1])
    no_cmb = isinstance(dep, str)
    if no_cmb:
        dep = None                                        # nothing injected below z = 3000
    tag = _tag(scen, Mi)
    par = write_class_tables(cfg, bg, inj, dep, tag)
    if no_cmb:
        res = dict(f95=np.inf, chi2_lcdm=np.nan, n_class_runs=0, status="gone_before_z3000_no_CMB_limit", grid_f=[], grid_dchi2=[])
    else:
        res, _, _ = planck_lite_limit(cfg, PlanckLite(cfg), par, tag, f_ref=1e-13, cl0=cl0, derivs_lcdm=derivs)
        if late_fraction < 0.75:
            res["status"] += "+early_injection_unreliable"
    # distortions are linear in f_PBH for small injection: compute at a small reference value
    f_sd = 1e-8 if not np.isfinite(res["f95"]) else min(1e-8, 0.1 * res["f95"])
    try:
        sd, _ = distortions(cfg, par, tag, f_pbh=f_sd)
        sd = {k: v / f_sd for k, v in sd.items()}
    except RuntimeError as exc:
        print(f"[warning] distortion run failed for {tag}: {str(exc)[:200]}")
        sd = {}
    out = dict(scenario=scen, M=Mi, **res, late_fraction=late_fraction, mu_per_f=sd.get("mu", np.nan), y_per_f=sd.get("y", np.nan),
               dNeff_per_f=delta_Neff_dark_radiation(bg, inj, 1.0), class_params=par)
    out["f95_FIRAS_mu"] = FIRAS["mu"] / out["mu_per_f"] if out["mu_per_f"] > 0 else np.inf
    out["f95_FIRAS_y"] = FIRAS["y"] / out["y_per_f"] if out["y_per_f"] > 0 else np.inf
    # FIRAS limits above ~1e-3 lie outside the linear regime of the reference run: recheck there
    out["sd_linear_regime"] = bool(min(out["f95_FIRAS_mu"], out["f95_FIRAS_y"]) < 1e-2)
    return out


def run_cmb_and_sd_limits(cfg: Config, scenarios: dict, masses=None):
    """Stages 5-7: CLASS tables, linearised Planck-lite limit and FIRAS mu/y limits."""
    masses = masses if masses is not None else cfg.target_masses
    pl = PlanckLite(cfg)
    base = class_base_params(cfg)
    cl0 = run_class(cfg, base, "lcdm")["cl"]
    derivs = {}
    for k, s in LCDM_STEPS.items():
        up = dict(base); dn = dict(base); up[k] = base[k] + s; dn[k] = base[k] - s
        derivs[k] = (pl.binned(run_class(cfg, up, f"d_{k}_up")["cl"]) -
                     pl.binned(run_class(cfg, dn, f"d_{k}_dn")["cl"])) / (2 * s)
    jobs = [(cfg, s, float(M), cl0, derivs) for s in scenarios for M in masses]
    with ProcessPoolExecutor(cfg.n_workers) as ex:
        return list(ex.map(_cmb_job, jobs))


def cosmic_dawn_21cm(cfg: Config, scen, Mi, f_pbh, z_eval=(20.0, 17.0, 15.0)):
    """Stage 8 (projection only): DarkHistory WITH backreaction at a given f_PBH (e.g. the CMB
    limit) -> gas temperature T_k(z) and x_e(z) versus the standard history, and the global
    21-cm signal in the saturated-coupling limit (T_s = T_k).  Astrophysical heating and
    Lyman-alpha coupling are NOT modelled: quote the shift in T_k, not an absolute T21."""
    import darkhistory.physics as phys
    bg = Background(cfg)
    inj = load_injection(cfg, scen, Mi)
    dep = deposition_darkhistory(cfg, bg, inj, f_pbh=f_pbh, backreaction=True)
    rs = dep["rs"]; z = rs - 1
    kB = 8.617333262e-5                                    # eV/K
    Tk = dep["Tm"] / kB; Tk_std = phys.Tm_std(rs) / kB
    xHI = 1 - dep["x"][:, 0]; xHI_std = 1 - phys.xHII_std(rs)
    rows = []
    for ze in z_eval:
        i = np.argmin(abs(z - ze))
        rows.append(dict(z=float(z[i]), Tk=float(Tk[i]), Tk_std=float(Tk_std[i]),
                         T21=float(T21_saturated(z[i], xHI[i], Tk[i], cfg)),
                         T21_std=float(T21_saturated(z[i], xHI_std[i], Tk_std[i], cfg))))
    return rows


# ========================================================================================
# CASE LISTS: any set of (scenario, mass) pairs, for the accuracy check and the MCMC
# ========================================================================================
_D = DarkSpecies
SCEN = {"SM": [],
        "DR_scalar_N10": [_D("phi", "invisible", spin=0.0, dof=10, mass_GeV=0.0)],
        "DR_scalar_N100": [_D("phi", "invisible", spin=0.0, dof=100, mass_GeV=0.0)],
        "ALP_10MeV_late": [_D("a", "alp_gg", spin=0.0, dof=1, mass_GeV=0.01, coupling=1e-15)],
        "DP_5MeV_late": [_D("Ap", "dp_ee", spin=1.0, dof=3, mass_GeV=0.005, coupling=1e-14)]}


def f_smooth_qcd(M):
    """SM mass-loss function, dM/dt = -5.34e25 f/M^2 g/s: Acharya & Khatri (arXiv:2002.00898) Eq. 3.4 with the QCD
    switch of Stoecker et al. (arXiv:1801.01871) Eq. 4.6 (300 MeV, sigma = 0.1)."""
    T = 1.05803e13 / M; Q = 1 / (1 + np.exp(-np.log10(T / 0.3) / 0.1)); e = lambda m, x: np.exp(-m / (x * T))
    return (1.0 + 0.569 * (e(5.11e-4, 4.53) + e(0.10566, 4.53))
            + 3 * 0.569 * Q * sum(e(m, 4.53) for m in (2.2e-3, 4.7e-3, 0.095, 1.27, 4.18))
            + 0.569 * Q * e(1.777, 4.53)                      # tau lepton, with Q as printed in Eq. 3.4 (missing in v7)
            + 0.963 * Q * e(0.6, 6.04) + (1 - Q) * 0.267 * (e(0.135, 2.66) + 2 * e(0.1396, 2.66)))


def gradual_emission(cfg):
    """Emission tables with the gradual quark-hadron switch, written to cfg.work_dir (once)."""
    if os.path.exists(f"{cfg.work_dir}/emission_SM.npz"):
        return
    import copy
    raw = copy.deepcopy(cfg); raw.work_dir = cfg.work_dir + "_abrupt"; cfg.dark = raw.dark = all_species(SCEN)
    build_emission_tables(raw, verbose=False); os.makedirs(cfg.work_dir, exist_ok=True)
    for f in os.listdir(raw.work_dir):
        if f.startswith("emission_dark"):
            shutil.copyfile(f"{raw.work_dir}/{f}", f"{cfg.work_dir}/{f}")
    d = dict(np.load(f"{raw.work_dir}/emission_SM.npz")); r = 5.34e25 * f_smooth_qcd(d["M"]) * GEV_PER_G / d["M"] ** 2 / d["P_tot"]
    r = np.where(d["M"] < 1e12, r[np.argmin(abs(d["M"] - 1e12))], r)
    for k in ("P_tot", "P_gam", "P_ele"): d[k] = d[k] * r
    for k in ("S_gam", "S_ele"): d[k] = d[k] * r[:, None]
    np.savez(f"{cfg.work_dir}/emission_SM.npz", **d)


def lcdm_derivs(cfg):
    base = class_base_params(cfg); pl = PlanckLite(cfg); cl0 = run_class(cfg, base, "lcdm")["cl"]; der = {}
    for k, st in LCDM_STEPS.items():
        up = {**base, k: base[k] + st}; dn = {**base, k: base[k] - st}
        der[k] = (pl.binned(run_class(cfg, up, f"d_{k}_up")["cl"]) - pl.binned(run_class(cfg, dn, f"d_{k}_dn")["cl"])) / (2 * st)
    return cl0, der


def run_cases(cfg, cases, say=print):
    """Injection, DarkHistory and fast limit for a list of (scenario, mass).  Finished depositions are kept."""
    import time
    cfg.save(); cases = [(s, float(M)) for s, M in cases]
    todo = [c for c in cases if not os.path.exists(os.path.join(cfg.work_dir, "deposition", _tag(*c) + ".npz"))]
    t = time.time()
    with ProcessPoolExecutor(min(cfg.n_workers, len(cases))) as ex:
        list(ex.map(_inj_job, [(cfg, s, SCEN[s], M) for s, M in cases]))
    say(f"injection {time.time()-t:.0f} s"); t = time.time()
    if cfg.deposition == "darkhistory" and todo:
        if cfg.dh_tf_mode == "table":
            dh_preload(cfg)
        with ProcessPoolExecutor(min(cfg.dh_workers or cfg.n_workers, len(todo))) as ex:
            list(ex.map(_dep_job, [(cfg, s, M) for s, M in todo]))
        say(f"DarkHistory {time.time()-t:.0f} s"); t = time.time()
    cl0, der = lcdm_derivs(cfg)
    with ProcessPoolExecutor(min(cfg.n_workers, len(cases))) as ex:
        out = list(ex.map(_cmb_job, [(cfg, s, M, cl0, der) for s, M in cases]))
    say(f"limits {time.time()-t:.0f} s")
    return out, der
