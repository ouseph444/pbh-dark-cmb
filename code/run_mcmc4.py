#!/usr/bin/env python
"""Fourth Planck 2018 MCMC (Cobaya + CLASS), gradual quark-hadron switch with the tau lepton.
Question: does dark radiation make the CMB limit WEAKER again near 1e14 g?  Three cases, six chains each:
  100 dark scalars at 1e14 g and at 1.2e14 g,  30 dark scalars at 1.2e14 g
The Standard Model limits at these masses come from the first and third MCMC.  It reuses the finished scan run_v8_scan.
Everything is written to the new folder mcmc4; earlier results are not touched.  Run the steps in this order:
  env/bin/python run_mcmc4.py prepare
  env/bin/python run_mcmc4.py test
  nohup env/bin/python run_mcmc4.py run > run_mcmc4.out 2>&1 &
  env/bin/python run_mcmc4.py status
Starting 'run' again continues the existing chains.  At the end the results are packed in mcmc_fourth.tar.gz."""
import os
if os.environ.get("PBH_CHAIN") is None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import argparse, glob, json, shutil, signal, subprocess, sys, tarfile, time, warnings
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["prepare", "test", "run", "status", "_chain"]); ap.add_argument("yaml", nargs="?")
ap.add_argument("--root", default="/opt/pbh_recast"); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--chains", type=int, default=6)
ap.add_argument("--max-hours", type=float, default=72); ap.add_argument("--stop", type=float, default=0.05, help="target R-1 between the chains of a case")
ap.add_argument("--test-mode", action="store_true"); ap.add_argument("--packages", default=None); ap.add_argument("--dir", default="mcmc4"); ap.add_argument("--workers", type=int, default=40); ap.add_argument("--force", action="store_true", help="start even if another job is running")
A = ap.parse_args(); W = A.root; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore", category=RuntimeWarning)
CASES = [("run_v8_scan", "DR_scalar_N100", 1e14), ("run_v8_scan", "DR_scalar_N100", 1.2e14), ("run_v8_scan", "DR_scalar_N30", 1.2e14)]
D = f"{W}/{A.dir}"; PK = A.packages or f"{W}/cobaya_packages"

if A.step == "_chain":                                   # one chain, started by 'run'
    from cobaya.yaml import yaml_load_file
    from cobaya.run import run
    info = yaml_load_file(A.yaml); run(info, resume=True); sys.exit(0)

import pbhrecast_v8 as pr
if A.step != "status" and A.dir != "mcmc4": sys.exit("--dir is only for 'status'")
if A.step in ("prepare", "run") and not A.force:
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try: q = open(p, "rb").read().split(b"\0")
        except OSError: continue
        if any(os.path.basename(x) in (b"run_mcmc.py", b"run_mcmc2.py", b"run_mcmc3.py", b"run_accuracy.py", b"run_scan.py", b"run_darkphoton.py") for x in q[1:3]): sys.exit("Another MCMC or scan is still running: wait for it before this step.")
log = open(f"{W}/run_mcmc4.log", "a")
def say(*a):
    s = time.strftime("%d %b %H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()
def inputs():
    if not os.path.exists(f"{D}/cases.json"): sys.exit("run the 'prepare' step first")
    return json.load(open(f"{D}/cases.json"))
def samples(tag, burn=0.3):
    """chains of one case after burn-in: list of (weights, f, minus-log-post), thinned by nothing"""
    out = []
    for i in range(A.chains):
        f = f"{D}/{tag}/c{i}.1.txt"
        if not os.path.exists(f): continue
        try:
            names = open(f).readline().lstrip("#").split(); x = np.loadtxt(f, ndmin=2)
        except Exception: continue
        if len(x) < (12 if A.test_mode else 40): continue
        x = x[int(burn * len(x)):]; out.append((x[:, 0], x[:, names.index("fs")], x[:, [names.index(n) for n in ("omega_b", "omega_cdm", "h100", "logA", "n_s", "z_reio", "fs")]]))
    return out
def summary(tag, scale):
    ch = samples(tag)
    if len(ch) < 2: return dict(chains=len(ch), rows=0, R=np.inf, f95=np.nan, err=np.nan)
    m = np.array([np.average(p, axis=0, weights=w) for w, _, p in ch]); v = np.array([np.average((p - k) ** 2, axis=0, weights=w) for (w, _, p), k in zip(ch, m)])
    R = float(np.max(m.var(axis=0, ddof=1) / v.mean(axis=0)))              # variance of the chain means / mean variance (Gelman-Rubin R-1)
    def q(w, f): o = np.argsort(f); c = np.cumsum(w[o]); return float(np.interp(0.95, (c - 0.5 * w[o]) / c[-1], f[o]))
    each = [q(w, f) for w, f, _ in ch]; al = q(np.concatenate([c[0] for c in ch]), np.concatenate([c[1] for c in ch]))
    return dict(chains=len(ch), rows=int(sum(len(c[0]) for c in ch)), R=R, f95=al * scale, err=float(np.std(each, ddof=1) / np.sqrt(len(each))) * scale)

if A.step == "prepare":
    from cobaya.yaml import yaml_dump
    import classy
    c = pr.Config(blackhawk_dir=f"{W}/blackhawk_v2.3", class_dir=f"{W}/class_public", planck_lite_dir=f"{W}/planck-lite-py", dh_data_dir=f"{W}/dh_data",
                  work_dir=f"{W}/run_v8_mcmc4", bh_mass_grid=(8.0, 18.5, 211), E_number=300, T_switch_GeV=0.35,
                  n_workers=A.workers, dh_workers=9, dh_coarsen=12, deposition="darkhistory")
    for w, sc, M in CASES:
        for f in (f"{W}/{w}/histories.npz", f"{W}/{w}/limits/{pr._tag(sc, M)}.json", f"{W}/{w}/deposition/{pr._tag(sc, M)}.npz"):
            if not os.path.exists(f): sys.exit(f"missing {f}: this file comes from run_scan.py or run_darkphoton.py")
    # the abrupt part of the scans reused the names of the CLASS tables, so the gradual tables are written again under new names
    os.makedirs(c.work_dir, exist_ok=True); bg = pr.Background(c); lims = []
    for w, sc, M in CASES:
        h = np.load(f"{W}/{w}/histories.npz")[pr._tag(sc, M)]; i = dict(zip(("t", "z", "M", "P_vis", "P_dark_inv", "P_tot", "C_vis"), h), Mi=M)
        r = json.load(open(f"{W}/{w}/limits/{pr._tag(sc, M)}.json")); c.work_dir = f"{W}/{w}"; dep = pr.load_deposition(c, sc, M); c.work_dir = f"{W}/run_v8_mcmc4"
        r["class_params"] = pr.write_class_tables(c, bg, i, dep, "mcmc4_" + pr._tag(sc, M)); lims.append(r)
    say("tables written; reference derivatives next"); cl0, der = pr.lcdm_derivs(c)
    # the pip-installed classy reads data files from its own folder: put the injection tables there
    dst = os.path.join(os.path.dirname(classy.__file__), "external/heating/pbhrecast_v8"); shutil.copytree(f"{c.class_dir}/external/heating/pbhrecast_v8", dst, dirs_exist_ok=True)
    # starting covariance: Fisher matrix of plik-lite + tau prior; tau -> z_reio with dtau/dz ~ 0.0081, A_s -> ln A_s, h -> 100 h
    pl = pr.PlanckLite(c); keys = list(pr.LCDM_STEPS); M = np.column_stack([der[k] for k in keys]); F = M.T @ pl.like.fisher @ M; it = keys.index("tau_reio"); F[it, it] += 1 / 0.0073 ** 2
    S = np.diag([{"h": 100., "A_s": 1 / c.A_s, "tau_reio": 1 / 0.0081}.get(k, 1.) for k in keys]); C0 = S @ np.linalg.inv(F) @ S
    names = [{"h": "h100", "A_s": "logA", "tau_reio": "z_reio"}.get(k, k) for k in keys]; sd = np.sqrt(np.diag(C0)); mean = dict(omega_b=c.omega_b, omega_cdm=c.omega_cdm, h100=100 * c.h, logA=np.log(1e10 * c.A_s), n_s=c.n_s, z_reio=7.67)
    pri = dict(omega_b=(0.018, 0.027), omega_cdm=(0.09, 0.15), h100=(55., 80.), logA=(2.6, 3.5), n_s=(0.85, 1.08), z_reio=(4.0, 14.0)); lat = dict(omega_b=r"\Omega_b h^2", omega_cdm=r"\Omega_c h^2", h100="H_0", logA=r"\ln(10^{10}A_s)", n_s="n_s", z_reio=r"z_\mathrm{reio}")
    base = pr.class_base_params(c); o0 = pr.run_class(c, {**base, "thermodynamics_verbose": 1}, "cov_lcdm"); X0 = pl.binned(o0["cl"]); zr0 = o0["z_reio"]
    rec = {}
    for r in lims:
        tag = pr._tag(r["scenario"], r["M"]); s = r["f95"] / 2                       # sampled parameter fs = f_PBH / s, of order one
        if not np.isfinite(s): say("no fast limit for", tag, "- left out"); continue
        rec[tag] = dict(scenario=r["scenario"], M=r["M"], f95_fast=r["f95"], scale=s); os.makedirs(f"{D}/{tag}", exist_ok=True)
        # response to the PBH fraction at fixed z_reio, so that its overlap with amplitude and optical depth is in the starting covariance
        q = pr.class_base_params(c); q.pop("tau_reio"); q.update(z_reio=zr0, thermodynamics_verbose=1, **{k: v for k, v in r["class_params"].items() if k != "DM_decay_fraction"}, DM_decay_fraction=s)
        o = pr.run_class(c, q, "cov_" + tag); G = np.column_stack([M, pl.binned(o["cl"]) - X0]); tv = np.zeros(7); tv[it] = 1.0; tv[6] = o["tau_reio"] - c.tau_reio
        F7 = G.T @ pl.like.fisher @ G + np.outer(tv, tv) / 0.0073 ** 2; F7[6, 6] += 1.0; S7 = np.diag(list(np.diag(S)) + [1.0]); cov = S7 @ np.linalg.inv(F7) @ S7
        np.savetxt(f"{D}/{tag}/start.covmat", cov, header=" ".join(names + ["fs"]), comments="# ")
        par = {n: dict(prior=dict(min=pri[n][0], max=pri[n][1]), ref=dict(dist="norm", loc=float(mean[n]), scale=float(sd[names.index(n)])), proposal=float(sd[names.index(n)]), latex=lat[n]) for n in names}
        par["logA"]["drop"] = par["h100"]["drop"] = True
        par["fs"] = dict(prior=dict(min=0., max=20.), ref=dict(dist="uniform", min=0.0, max=1.5), proposal=0.8, drop=True, latex=r"f_\mathrm{PBH}/s")
        par["A_s"] = dict(value="lambda logA: 1e-10*np.exp(logA)"); par["h"] = dict(value="lambda h100: h100/100"); par["DM_decay_fraction"] = dict(value=f"lambda fs: {s!r}*fs"); par["tau_reio"] = dict(latex=r"\tau")
        extra = {k: v for k, v in r["class_params"].items() if k != "DM_decay_fraction"}; extra.update(N_ur=2.0308, N_ncdm=1, m_ncdm=0.06, T_ncdm=0.71611, T_cmb=c.T_cmb)   # Planck baseline: one 0.06 eV neutrino, N_eff = 3.044
        info = dict(theory={"pbh_classy.PBHClassy": dict(python_path=HERE, extra_args=extra, stop_at_error=False)}, params=par, packages_path=PK,
                    likelihood={"planck_2018_lowl.TT": None, "planck_2018_lowl.EE": None, "planck_2018_highl_plik.TTTEEE_lite_native": None, "planck_2018_lensing.native": None},
                    sampler=dict(mcmc=dict(covmat=f"{D}/{tag}/start.covmat", learn_proposal=True, Rminus1_stop=0.005, Rminus1_cl_stop=0.05, max_tries="100d", output_every="60s", measure_speeds=False)))
        rng = np.random.default_rng(int(r["M"] / 1e11) + len(r["scenario"]))
        for i in range(A.chains):                         # dispersed starting points along the degeneracy
            f0 = rng.uniform(0.05, 1.0); x = rng.multivariate_normal(np.array([mean[n] for n in names]) + cov[:6, 6] / cov[6, 6] * f0, 1.5 * (cov[:6, :6] - np.outer(cov[:6, 6], cov[:6, 6]) / cov[6, 6]))
            par["fs"]["ref"] = float(f0); par["fs"]["proposal"] = float(np.sqrt(cov[6, 6]))
            for n, v in zip(names, x): par[n]["ref"] = float(np.clip(v, pri[n][0] * 1.001, pri[n][1] * 0.999))
            info["output"] = f"{D}/{tag}/c{i}"; open(f"{D}/{tag}/c{i}_input.yaml", "w").write(yaml_dump(info))
    json.dump(rec, open(f"{D}/cases.json", "w"), indent=1); say(f"prepared {len(rec)} cases x {A.chains} chains in {D}")
elif A.step == "test":
    from cobaya.yaml import yaml_load_file
    from cobaya.model import get_model
    for tag, r in inputs().items():
        info = yaml_load_file(f"{D}/{tag}/c0_input.yaml"); info.pop("output"); info.pop("sampler"); m = get_model(info)
        p = dict(omega_b=0.02237, omega_cdm=0.12, h100=67.36, logA=3.0445, n_s=0.9649, z_reio=7.67)
        p.update({n: 1.0 for n in m.parameterization.sampled_params() if n == "A_planck"})
        x0 = -2 * m.loglike({**p, "fs": 0.0}, return_derived=False); t = time.time(); x1 = -2 * m.loglike({**p, "fs": 2.0}, return_derived=False)
        say(f"{tag:28s} chi2 without holes {x0:8.2f}   at the fast limit {x1:8.2f}   {time.time()-t:.1f} s per point"); m.close()
elif A.step == "status":
    import pandas as pd
    def lim(w, f): o = np.argsort(f); c = np.cumsum(w[o]); return float(np.interp(0.95, (c - 0.5 * w[o]) / c[-1], f[o]))
    rows = []
    for t, r in inputs().items():
        s = summary(t, r["scale"]); ch = samples(t); z6 = np.nan
        if ch:
            w, f, z = [np.concatenate(v) for v in zip(*[(c[0], c[1], c[2][:, 5]) for c in ch])]; k = z > 6.0
            if k.sum() > 50: z6 = lim(w[k], f[k]) * r["scale"]
        rows.append(dict(scenario=r["scenario"], M=r["M"], chains=s["chains"], rows=s["rows"], R_minus_1=s["R"], f95_mcmc=s["f95"], error=s["err"], f95_zreio_above_6=z6, f95_fast=r["f95_fast"], mcmc_over_fast=s["f95"] / r["f95_fast"]))
    df = pd.DataFrame(rows); df.to_csv(f"{W}/{A.dir}_summary.csv", index=False); print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if A.dir == "mcmc4":                                 # Standard Model limits (value, error) from the first (1e14 g) and third (1.2e14 g) MCMC
        df = pd.concat([df, pd.DataFrame([dict(scenario="SM", M=1e14, f95_mcmc=1.688e-9, error=6.0e-11, f95_fast=3.163e-9, f95_zreio_above_6=np.nan), dict(scenario="SM", M=1.2e14, f95_mcmc=2.405e-9, error=2.9e-11, f95_fast=5.464e-9, f95_zreio_above_6=2.379e-9)])], ignore_index=True)
    sm = df[df.scenario == "SM"].set_index("M"); print("\nlimit divided by the Standard Model limit (below 1 = dark radiation makes it stronger):")
    for _, x in df[df.scenario.str.startswith("DR") & df.M.isin(sm.index)].iterrows():
        y = sm.loc[x.M]; q = x.f95_mcmc / y.f95_mcmc
        print(f"  {x.scenario:16s} {x.M:.1e} g   MCMC {q:.2f} +- {q * np.hypot(x.error / x.f95_mcmc, y.error / y.f95_mcmc):.2f}   with z_reio > 6: {x.f95_zreio_above_6 / y.f95_zreio_above_6:.2f}   fast method {x.f95_fast / y.f95_fast:.2f}")
elif A.step == "run":
    rec = inputs(); t0 = time.time(); signal.signal(signal.SIGTERM, lambda *_: sys.exit('stopped')); P = {}; tries = {}; done = set(); env = {**os.environ, "PBH_CHAIN": "1", "OMP_NUM_THREADS": str(A.threads), "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    def start(t, i):
        P[t, i] = (subprocess.Popen([sys.executable, os.path.abspath(__file__), "_chain", f"{D}/{t}/c{i}_input.yaml"], stdout=open(f"{D}/{t}/c{i}.out", "a"), stderr=subprocess.STDOUT, env=env, cwd=D), time.time()); tries[t, i] = tries.get((t, i), 0) + 1
    def stop(p):
        if p.poll() is None:
            p.terminate()
            try: p.wait(20)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
    for t in rec:
        for i in range(A.chains): start(t, i)
    say(f"=== started {len(P)} chains, {A.threads} threads each"); last = time.time()
    try:
        while len(done) < len(rec) and time.time() - t0 < A.max_hours * 3600:
            time.sleep(10 if A.test_mode else 60)
            for (t, i), (p, ts) in list(P.items()):
                if t in done: continue
                f = f"{D}/{t}/c{i}.1.txt"; act = max(ts, os.path.getmtime(f) if os.path.exists(f) else 0)
                if p.poll() is not None or time.time() - act > 3600:
                    if p.poll() == 0: continue                                        # this chain has converged by itself
                    if tries[t, i] >= 20: continue
                    say("restarting", t, "chain", i, "(stopped)" if p.poll() is not None else "(frozen for an hour)"); stop(p); start(t, i)
            if time.time() - last > (20 if A.test_mode else 1800):
                last = time.time()
                for t, r in rec.items():
                    if t in done: continue
                    s = summary(t, r["scale"]); say(f"{t:28s} rows={s['rows']:6d} R-1={s['R']:.3f} f95={s['f95']:.3e} +- {s['err']:.1e} (fast {r['f95_fast']:.3e})")
                    if s["chains"] == A.chains and s["rows"] > 4000 and s["R"] < A.stop and s["err"] < 0.05 * s["f95"]:
                        done.add(t); say(t, "finished"); [stop(P[t, i][0]) for i in range(A.chains)]
    finally:
        for p, _ in P.values(): stop(p)
    subprocess.run([sys.executable, os.path.abspath(__file__), "status", "--root", W])
    with tarfile.open(f"{W}/mcmc_fourth.tar.gz", "w:gz") as t:
        for f in (A.dir, f"{A.dir}_summary.csv", "run_mcmc4.log"):
            if os.path.exists(f"{W}/{f}"): t.add(f"{W}/{f}", arcname=f)
    say("packed mcmc_fourth.tar.gz")
    say("=== ALL DONE" if len(done) == len(rec) else "=== stopped before every case converged: start 'run' again to continue")
