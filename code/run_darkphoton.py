#!/usr/bin/env python
"""Dark photon scan for the paper: black holes emit dark photons (3 spin states) that decay later, A' -> e+ e-.
Scans 5 dark photon masses x 5 lifetimes (couplings) x 7 black hole masses with the fast Planck limit of pbhrecast_v8.py.
Only couplings outside the published relic limits are used: Fradette et al. arXiv:1407.0993 (Fig. 1) and
Caputo, Park & Yun arXiv:2511.15785 (Fig. 5): lifetimes above 1.7e12 s are excluded by the CMB; at 100 MeV couplings
above 5e-15 are excluded by helium-3.
  nohup env/bin/python run_darkphoton.py > run_darkphoton.out 2>&1 &
  tail -5 run_darkphoton.log
Starting it again continues where it stopped.  At the end everything needed is packed in pbh_darkphoton.tar.gz."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"     # before numpy
import argparse, glob, json, sys, tarfile, time, warnings
from concurrent.futures import as_completed
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", default="/opt/pbh_recast"); ap.add_argument("--workers", type=int, default=70)
ap.add_argument("--dh-workers", type=int, default=40); ap.add_argument("--test", action="store_true"); A = ap.parse_args(); W = A.root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbhrecast_v8 as pr
warnings.filterwarnings("ignore", category=RuntimeWarning)          # DarkHistory's harmless overflow messages
for p in glob.glob("/proc/[0-9]*/cmdline"):
    try: q = open(p, "rb").read().split(b"\0")
    except OSError: continue
    if any(os.path.basename(x) in (b"run_mcmc.py", b"run_mcmc2.py", b"run_scan.py") for x in q[1:3]): sys.exit("An MCMC or run_scan.py is still running: wait for it first.")
log = open(f"{W}/run_darkphoton.log", "a")
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()

def eps_of(m_MeV, tau_s):                                  # kinetic mixing that gives this lifetime at rest
    return float(np.sqrt(pr.DarkSpecies("Ap", "dp_ee", spin=1.0, dof=3, mass_GeV=m_MeV * 1e-3, coupling=1.0).lifetime_s() / tau_s))
SC = {"SM": []}; PAR = {}
for m in (2, 5, 10, 30, 100):
    for tau in (5e11, 5e10, 5e9, 5e8, 1e8):
        e = eps_of(m, tau)
        if m >= 40 and e > 4.8e-15: continue               # excluded by helium-3 (arXiv:1407.0993)
        n = f"DP_{m}MeV_tau{tau:.0e}".replace("+", ""); PAR[n] = (m, tau, e)
        SC[n] = [pr.DarkSpecies("Ap", "dp_ee", spin=1.0, dof=3, mass_GeV=m * 1e-3, coupling=e)]
MASS = [1e12, 2e12, 4e12, 7e12, 1e13, 1.3e13, 2e13]
ABRUPT = ["SM", "DP_5MeV_tau5e08", "DP_5MeV_tau5e10"]
if A.test: MASS = [3e12, 1e13]; SC = {k: SC[k] for k in ("SM", "DP_5MeV_tau5e08")}
pr.SCEN.clear(); pr.SCEN.update(SC)

def one(cfg, s, M, cl0, der):
    r = pr._cmb_job((cfg, s, M, cl0, der)); return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}

def scan(label, work, scen):
    c = pr.Config(blackhawk_dir=f"{W}/blackhawk_v2.3", class_dir=f"{W}/class_public", planck_lite_dir=f"{W}/planck-lite-py", dh_data_dir=f"{W}/dh_data",
                  work_dir=f"{W}/{work}", bh_mass_grid=(8.0, 18.5, 211), E_number=300, T_switch_GeV=0.35, n_workers=A.workers, dh_workers=A.dh_workers,
                  dh_coarsen=12, deposition="darkhistory"); c.dark = pr.all_species(SC); t = time.time()
    if label == "gradual": pr.gradual_emission(c)
    say(label, f"emission tables {time.time()-t:.0f} s"); c.save(); bg = pr.Background(c); t = time.time()
    cases = [(s, M) for s in scen for M in MASS]
    with pr.ProcessPoolExecutor(min(A.workers, len(cases))) as ex: list(ex.map(pr._inj_job, [(c, s, SC[s], M) for s, M in cases]))
    info = {}
    for s, M in cases:
        i = pr.load_injection(c, s, M); info[s, M] = dict(t_ev=float(i["t_ev"]), z_evap=float(bg.z_of_t(min(float(i["t_ev"]), bg.t0))), visible=float(i["C_vis"][-1]) / (M * pr.GEV_PER_G))
    good = cases                                       # early evaporation is kept: the dark photons decay later
    for s, M in cases:
        i = pr.load_injection(c, s, M); info[s, M]["late_energy"] = float((i["C_vis"][-1] - np.interp(bg.t_of_z(2999.0), i["t"], i["C_vis"])) / (M * pr.GEV_PER_G))
    say(label, f"injection {time.time()-t:.0f} s; {len(cases)} cases"); t = time.time()
    todo = [k for k in good if not os.path.exists(os.path.join(c.work_dir, "deposition", pr._tag(*k) + ".npz"))]
    if todo:
        pr.dh_preload(c)
        with pr.ProcessPoolExecutor(min(A.dh_workers, len(todo))) as ex:
            fu = [ex.submit(pr._dep_job, (c, s, M)) for s, M in todo]
            for n, f in enumerate(as_completed(fu), 1):
                f.result()
                if n % 20 == 0 or n == len(fu): say(label, f"DarkHistory {n}/{len(fu)}, {time.time()-t:.0f} s")
    t = time.time(); os.makedirs(f"{c.work_dir}/limits", exist_ok=True); path = lambda k: f"{c.work_dir}/limits/{pr._tag(*k)}.json"
    todo = [k for k in good if not os.path.exists(path(k))]; bad = 0
    if todo:
        cl0, der = pr.lcdm_derivs(c)
        with pr.ProcessPoolExecutor(min(A.workers, len(todo))) as ex:
            fu = {ex.submit(one, c, s, M, cl0, der): (s, M) for s, M in todo}
            for n, f in enumerate(as_completed(fu), 1):
                k = fu[f]
                try: r = f.result(); json.dump(r, open(path(k) + ".tmp", "w")); os.replace(path(k) + ".tmp", path(k))
                except Exception as e: bad += 1; say(label, "FAILED", k, repr(e)[:200])
                if n % 20 == 0 or n == len(fu): say(label, f"limits {n}/{len(fu)}, {time.time()-t:.0f} s")
    rows = []
    for s, M in cases:
        row = dict(mass_loss=label, scenario=s, M=M, **info[s, M], deposited=np.nan, f95=np.nan, status="missing"); row.update(dict(zip(("mA_MeV", "tau_s", "eps"), PAR.get(s, (np.nan,) * 3))))
        if (s, M) in good and os.path.exists(path((s, M))):
            r = json.load(open(path((s, M)))); d = pr.load_deposition(c, s, M)
            row.update({k: v for k, v in r.items() if k not in ("class_params", "scenario", "M", "grid_f", "grid_dchi2")})
            if isinstance(d, dict): tz = bg.t_of_z(d["rs"] - 1); row["deposited"] = float(np.trapezoid(sum(d["P"].values()), tz) / np.trapezoid(d["Pinj"], tz))
            row["beta_prime_95"] = pr.beta_prime_from_f(r["f95"], M)
        elif (s, M) in good: row["status"] = "failed"
        rows.append(row)
    h = {}                                              # evaporation histories without the large spectra
    for s, M in cases:
        i = pr.load_injection(c, s, M); h[pr._tag(s, M)] = np.array([i[k] for k in ("t", "z", "M", "P_vis", "P_dark_inv", "P_tot", "C_vis")])
    np.savez_compressed(f"{c.work_dir}/histories.npz", **h)
    return c, pd.DataFrame(rows), bad

say(f"=== scan started, {os.cpu_count()} cores")
c1, g, b1 = scan("gradual", "run_v8_dp", list(SC)); c2, a, b2 = scan("abrupt", "run_v8_dp_abrupt", [s for s in ABRUPT if s in SC])
df = pd.concat([g, a], ignore_index=True); BBN = ([3.0e11, 4e11, 6e11, 1e12, 2e12, 3e12, 6e12, 1e13, 1.3e13], [4.1e-4, 4.1e-5, 2.1e-5, 2.1e-5, 2.4e-5, 2.6e-5, 3.4e-5, 4.3e-5, 5.0e-5])   # arXiv:2002.00898 Fig. 4, SM holes
df["BBN_SM_holes"] = np.exp(np.interp(np.log(df.M), np.log(BBN[0]), np.log(BBN[1]), right=np.nan)); df["f95_FIRAS"] = df[["f95_FIRAS_mu", "f95_FIRAS_y"]].min(axis=1); df["BBN_over_CMB"] = df.BBN_SM_holes / df.f95
ref = df[df.scenario == "SM"].set_index(["mass_loss", "M"]).f95
df["over_SM"] = [x.f95 / ref.get((x.mass_loss, x.M), np.nan) for x in df.itertuples()]; df.to_csv(f"{W}/darkphoton_limits.csv", index=False)
for lab, d in df.groupby("mass_loss", sort=False): say(f"{lab}: 95% limit on f_PBH\n" + d.pivot(index="scenario", columns="M", values="f95").reindex([s for s in SC if s in set(d.scenario)]).to_string(float_format=lambda v: f"{v:.2e}"))
with tarfile.open(f"{W}/pbh_darkphoton.tar.gz", "w:gz") as t:
    for f in ["darkphoton_limits.csv", "run_darkphoton.log"] + [f"{w}/{x}" for w in ("run_v8_dp", "run_v8_dp_abrupt") for x in ("config.json", "limits", "deposition", "histories.npz")]:
        if os.path.exists(f"{W}/{f}"): t.add(f"{W}/{f}", arcname=f)
say(f"packed pbh_darkphoton.tar.gz ({os.path.getsize(f'{W}/pbh_darkphoton.tar.gz')/1e6:.0f} MB)")
say("=== ALL DONE" if b1 + b2 == 0 else f"=== FINISHED WITH {b1 + b2} FAILED CASES: start the script again to retry them")
