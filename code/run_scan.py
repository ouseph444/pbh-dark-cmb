#!/usr/bin/env python
"""Final scan for the paper: fast Planck limits against black hole mass and number of massless dark species.
Uses pbhrecast_v8.py (tau lepton included).  Gradual quark-hadron switch for every scenario; abrupt switch for the
Standard Model and the scalars (this gives the uncertainty band).
  nohup env/bin/python run_scan.py > run_scan.out 2>&1 &
  tail -5 run_scan.log
Starting it again continues where it stopped.  At the end everything needed is packed in pbh_scan.tar.gz."""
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
    if any(os.path.basename(x) in (b"run_mcmc.py", b"run_mcmc2.py") for x in q[1:3]): sys.exit("An MCMC is still running: wait for it before the scan.")
log = open(f"{W}/run_scan.log", "a")
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()

D = pr.DarkSpecies; SC = {"SM": []}
for n in (1, 3, 10, 30, 100, 300, 1000): SC[f"DR_scalar_N{n}"] = [D("phi", "invisible", spin=0.0, dof=n, mass_GeV=0.0)]
for n in (10, 100, 1000):
    SC[f"DR_fermion_N{n}"] = [D("chi", "invisible", spin=0.5, dof=n, mass_GeV=0.0)]
    SC[f"DR_vector_N{n}"] = [D("V", "invisible", spin=1.0, dof=n, mass_GeV=0.0)]
MASS = [1.5e13, 2e13, 2.5e13, 3e13, 3.5e13, 4e13, 4.5e13, 5e13, 5.7e13, 6.5e13, 8e13, 1e14, 1.2e14, 1.5e14, 2e14, 3e14, 4e14, 6e14, 1e15]
if A.test: MASS = [1e13, 3e13, 5e13]; SC = {k: SC[k] for k in ("SM", "DR_scalar_N100", "DR_fermion_N10")}
pr.SCEN.clear(); pr.SCEN.update(SC)
Z_MAX = 3000.0          # holes that are gone before DarkHistory's starting redshift get no CMB limit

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
    good = [k for k in cases if info[k]["z_evap"] < Z_MAX]
    say(label, f"injection {time.time()-t:.0f} s; {len(good)} of {len(cases)} cases evaporate after z = {Z_MAX:.0f}"); t = time.time()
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
        row = dict(mass_loss=label, scenario=s, M=M, **info[s, M], deposited=np.nan, f95=np.nan, status="evaporates_before_z3000")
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

def ion_job(a):
    c, name, p = a; o = pr.run_class(c, p, "ion_" + name); t = np.array(o["thermo"], float); t = t[np.argsort(t[:, 0])]; return name, t[t[:, 0] < 3000.0]

def ionisation(c, df):
    """x_e(z) at the 95% limit for a few cases (for a figure)."""
    bg = pr.Background(c); b = pr.class_base_params(c); z0 = pr.run_class(c, {**b, "thermodynamics_verbose": 1}, "ion_z0")["z_reio"]; b.pop("tau_reio"); b["z_reio"] = z0; jobs = [(c, "LCDM", b)]
    for s in ("SM", "DR_scalar_N10", "DR_scalar_N100"):
        for M in (3e13, 5e13, 1e14):
            f = f"{c.work_dir}/limits/{pr._tag(s, M)}.json"
            if s in SC and os.path.exists(f):
                r = json.load(open(f))
                if np.isfinite(r["f95"]) and r["f95"] < 1:      # own tables: the abrupt scan reuses the file names of the gradual one
                    par = pr.write_class_tables(c, bg, pr.load_injection(c, s, M), pr.load_deposition(c, s, M), "ion_" + pr._tag(s, M))
                    jobs.append((c, pr._tag(s, M), {**b, **par, "DM_decay_fraction": r["f95"]}))
    with pr.ProcessPoolExecutor(min(A.workers, len(jobs))) as ex: np.savez_compressed(f"{W}/scan_ionisation.npz", **dict(ex.map(ion_job, jobs)))
    return len(jobs)

say(f"=== scan started, {os.cpu_count()} cores")
c1, g, b1 = scan("gradual", "run_v8_scan", list(SC))
import shutil
try: n = ionisation(c1, g); say(f"ionisation histories saved for {n} cases")
except Exception as e: say("ionisation histories failed (not needed for the limits):", repr(e)[:200])
c2, a, b2 = scan("abrupt", "run_v8_scan_abrupt", [s for s in SC if s == "SM" or "scalar" in s])
df = pd.concat([g, a], ignore_index=True); ref = df[df.scenario == "SM"].set_index(["mass_loss", "M"]).f95
df["over_SM"] = [x.f95 / ref.get((x.mass_loss, x.M), np.nan) for x in df.itertuples()]; df.to_csv(f"{W}/scan_limits.csv", index=False)
for lab, d in df.groupby("mass_loss", sort=False): say(f"{lab}: limit / Standard Model limit\n" + d.pivot(index="M", columns="scenario", values="over_SM")[[s for s in SC if s in set(d.scenario)]].to_string(float_format=lambda v: f"{v:.3g}"))
with tarfile.open(f"{W}/pbh_scan.tar.gz", "w:gz") as t:
    for f in ["scan_limits.csv", "scan_ionisation.npz", "run_scan.log"] + [f"{w}/{x}" for w in ("run_v8_scan", "run_v8_scan_abrupt") for x in ("config.json", "limits", "deposition", "histories.npz")]:
        if os.path.exists(f"{W}/{f}"): t.add(f"{W}/{f}", arcname=f)
say(f"packed pbh_scan.tar.gz ({os.path.getsize(f'{W}/pbh_scan.tar.gz')/1e6:.0f} MB)")
say("=== ALL DONE" if b1 + b2 == 0 else f"=== FINISHED WITH {b1 + b2} FAILED CASES: start the script again to retry them")
