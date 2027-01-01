# pbh-dark-cmb

**CMB limits on evaporating primordial black holes with dark-sector emission**

[![License: MIT](https://img.shields.io/badge/license-MIT-1E7B34.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1F6AA5.svg)](https://www.python.org)
[![Paper: arXiv number to be added](https://img.shields.io/badge/paper-arXiv%20number%20to%20be%20added-5A6270.svg)](#citation)

Primordial black holes (PBHs) that evaporate around or after recombination change the ionisation history of the Universe and the cosmic microwave background (CMB). If a dark sector exists, the PBHs also emit its light particles. This repository contains the code, the limit tables, the MCMC chains of 14 of the 20 points and the plotting scripts for the *Planck* 2018 limits on such PBHs, for two cases:
<p align="center">
  <img src="docs/images/pipeline.png" width="900" alt="Pipeline in six steps: BlackHawk emission, evaporation and decays, DarkHistory energy deposition, CLASS recombination and CMB spectra, fast plik-lite limits calibrated with Cobaya MCMC runs, and the final 95% limits">
</p>


- **Massless dark species** (scalars, fermions or vectors) that interact only through gravity.
- **A dark photon** *A′* that decays to e⁺e⁻ long after its emission.

You can use the tables and redraw every figure with a few common Python packages. The large physics codes are needed only to repeat the full calculation.

**Contents:** [Pipeline](#pipeline) · [Main results](#main-results) · [Quick start](#quick-start) · [Examples](#examples) · [Full calculation](#full-calculation) · [Files](#files) · [Tables](#tables) · [Assumptions](#assumptions-and-limits) · [Citation](#citation)

## Pipeline

<p align="center">
  <img src="docs/images/pipeline.png" width="900" alt="Pipeline in six steps: BlackHawk emission, evaporation and decays, DarkHistory energy deposition, CLASS recombination and CMB spectra, fast plik-lite limits calibrated with Cobaya MCMC runs, and the final 95% limits">
</p>

| Step | Code | What it does | What it passes on |
|---|---|---|---|
| 1 | [BlackHawk](https://blackhawk.hepforge.org) v2.3 | Hawking spectra of the Standard Model (SM) particles, gravitons and one dark species per run | Emitted power, photon and e± spectra |
| 2 | `pbhrecast_v8.py` | Mass loss *M(t)*, gradual or abrupt quark–hadron switch, late decays of the dark photon | Visible energy per time |
| 3 | [DarkHistory](https://github.com/hongwanliu/DarkHistory) | Energy deposited as heat, excitation, ionisation and low-energy photons | *f*<sub>eff</sub>(*z*) and the channel fractions |
| 4 | [CLASS](https://github.com/lesgourg/class_public) v3.4.5 with HyRec | Recombination history and lensed CMB spectra, with unmodified source code | *TT*, *TE* and *EE* spectra |
| 5a | [planck-lite-py](https://github.com/heatherprince/planck-lite-py) | Fast limit for every scan case: plik-lite, two low-ℓ *TT* bins and a prior on the optical depth | `limits/` |
| 5b | [Cobaya](https://github.com/CobayaSampler/cobaya) v3.6.2 | Full MCMC with the *Planck* 2018 high-ℓ, low-ℓ and lensing likelihoods at 20 points | `mcmc/` |
| 6 | `final_tables.py` | Fits the correction factor *F*(*z*<sub>evap</sub>) to the MCMC limits and applies it to the fast limits | `figures/data/` |

CLASS also gives the μ and y distortions of the CMB frequency spectrum, which are compared with the FIRAS limits.

## Main results

*f*<sub>PBH</sub> is the fraction of dark matter that the PBHs would make up today without evaporation. All limits are at 95%.

### Massless dark species

<p align="center">
  <img src="docs/images/fig3_limits.png" width="480" alt="Upper limits on the PBH abundance against the PBH mass for the Standard Model and for 10 to 1000 dark scalars, and their ratio to the Standard Model limit">
</p>

*Top: limits for SM emission (black) and with N<sub>s</sub> massless real scalars. Lines are corrected fast limits and symbols are MCMC limits. The grey band shows the effect of the quark–hadron switch, and grey lines are published SM limits. Bottom: ratio to the SM limit.*

Dark emission shortens the PBH lifetime and reduces the visible energy. For 10 to 100 scalars, the limit therefore becomes **weaker** for light PBHs, **stronger** in a mass window and **weaker** again for heavier PBHs. The window moves to higher mass when the number of species grows.

<p align="center">
  <img src="docs/images/fig4_dark_radiation_map.png" width="500" alt="Map of the ratio of the limit with dark scalars to the Standard Model limit, against the PBH mass and the number of scalars">
</p>

*Ratio to the SM limit. Blue: the limit is stronger. Red: it is weaker. Symbols are MCMC results.*

| Case (MCMC) | PBH mass | SM emission | With dark scalars |
|---|---|---|---|
| 10 scalars | 3×10¹³ g | 3.1×10⁻¹¹ | 5.2×10⁻¹¹ (weaker) |
| 100 scalars | 5×10¹³ g | 2.4×10⁻¹⁰ | 1.1×10⁻¹⁰ (stronger) |
| 100 scalars | 1.2×10¹⁴ g | 2.4×10⁻⁹ | 3.2×10⁻⁹ (weaker) |

### Dark photon with late decays

<p align="center">
  <img src="docs/images/fig6_dark_photon.png" width="820" alt="Left: limits on the PBH abundance for a 5 MeV dark photon with three lifetimes. Right: ratio of the nucleosynthesis limit to the CMB limit against dark photon mass and kinetic mixing">
</p>

*(a) CMB limits for a 5 MeV dark photon, compared with published limits for SM emission. (b) Ratio of the nucleosynthesis (BBN) limit to the CMB limit at 10¹² g. The CMB limit is stronger below the black line.*

The late decays extend the CMB limit down to 10¹² g, the lowest mass that was computed. For a mass of 5 MeV and a lifetime of 5×10¹⁰ s, the MCMC gives *f*<sub>PBH</sub> < 7.2×10⁻⁷ at 10¹² g and < 1.23×10⁻⁸ at 10¹³ g. The published BBN limits for SM emission are about 30 and 3500 times weaker.

## Quick start

This needs only NumPy, SciPy, pandas and Matplotlib.

```bash
git clone https://github.com/ouseph444/pbh-dark-cmb.git
cd pbh-dark-cmb
pip install -r requirements.txt
python figures/scripts/make_all.py      # redraws all figures in figures/figures/
python code/final_tables.py             # fits F and checks the final tables
```

## Examples

Run these from the main folder of the repository.

**Read a limit**

```python
import pandas as pd

d = pd.read_csv("figures/data/dark_radiation_limits.csv")
row = d[(d.mass_loss == "gradual") & (d.scenario == "DR_scalar_N100") & (d.M_g == 5e13)].iloc[0]
print(f"f_PBH < {row.f95_corrected:.2e}")      # f_PBH < 1.12e-10
```

**Estimate the limit for another dark sector**

If most of the visible energy is released during the evaporation itself, the limit depends mainly on two numbers: the redshift of evaporation and the fraction of the PBH mass that is released as photons, electrons and positrons. For the gradual switch, the rule agrees with the scan within 25% for 26 < *z*<sub>evap</sub> < 1149. It does not apply to late decays.

```python
import numpy as np

z_table = [26, 39, 66, 111, 156, 221, 293, 397, 551, 783, 1149]                             # table 4 of the paper
e_table = np.array([122, 83, 50, 29, 19, 9.7, 6.3, 2.9, 1.5, 1.4, 4.2]) * 1e-11


def f95(z_evap, visible_fraction):
    log_e = np.interp(np.log(z_evap), np.log(z_table), np.log(e_table), left=np.nan, right=np.nan)
    return np.exp(log_e) / visible_fraction


print(f"{f95(422, 0.094):.1e}")                # 2.7e-10, 100 scalars at 6.5e13 g (MCMC: 2.8e-10)
```

**Compute a limit from the MCMC chains**

```python
import glob, gzip
import numpy as np

w, f = [], []
for name in glob.glob("mcmc/chains/run2/DR_scalar_N100_M5.000e13/c*.txt.gz"):
    with gzip.open(name, "rt") as file:
        columns = file.readline().lstrip("#").split()
        x = np.loadtxt(file)
    x = x[int(0.3 * len(x)):]                                                               # burn-in
    w.append(x[:, 0]); f.append(x[:, columns.index("DM_decay_fraction")])                   # this column is f_PBH
w, f = np.concatenate(w), np.concatenate(f)
order = np.argsort(f); cdf = np.cumsum(w[order]) / w.sum()
print(f"f_PBH < {np.interp(0.95, cdf, f[order]):.2e}")                                      # f_PBH < 1.09e-10
```

## Full calculation

The scripts were written for a Linux workstation with many cores.

**1. External codes.** They are not included here. Install them from their own pages and put them in one folder. Use its **absolute path** as `FOLDER` in the commands below:

```
FOLDER/
├── blackhawk_v2.3/      BlackHawk v2.3, compiled (BlackHawk_inst.x)
├── class_public/        CLASS v3.4.5, compiled
├── planck-lite-py/      github.com/heatherprince/planck-lite-py
├── dh_data/             DarkHistory data files, doi.org/10.5281/zenodo.13931543
└── cobaya_packages/     Planck 2018 likelihoods, installed by Cobaya
```

The file `requirements-pipeline.txt` contains Cobaya and the Python wrapper of CLASS (`classy`). DarkHistory must be installed in the same Python environment. The packages and the likelihoods are installed with:

```bash
pip install -r requirements-pipeline.txt
cobaya-install planck_2018_lowl.TT planck_2018_lowl.EE planck_2018_highl_plik.TTTEEE_lite_native planck_2018_lensing.native -p FOLDER/cobaya_packages
```

**2. Scans.** Run them one after the other. A scan that was stopped continues where it ended.

```bash
python code/run_scan.py       --root FOLDER --workers 70 --dh-workers 40     # massless species
python code/run_darkphoton.py --root FOLDER --workers 70 --dh-workers 40     # dark photon
```

With `--test`, the scans run a few cases only. Delete the folders of the test (`FOLDER/run_v8_scan*` or `FOLDER/run_v8_dp*`) before the full scan, because their emission tables are incomplete.

**3. MCMC.** Each script has the same steps. `run_mcmc3.py` needs both finished scans, and `run_mcmc4.py` needs the first one.

```bash
python code/run_mcmc2.py prepare --root FOLDER      # injection tables and input files
python code/run_mcmc2.py test    --root FOLDER      # one likelihood evaluation per case
python code/run_mcmc2.py run     --root FOLDER      # all chains, can be stopped and continued
python code/run_mcmc2.py status  --root FOLDER      # convergence and limits so far
```

Run 1 in `code/first_run/` works in the same way, but first needs a copy of the CLASS wrapper: `cp code/pbh_classy.py code/first_run/`.

**4. Final tables.** The scans write `scan_limits.csv` and `darkphoton_limits.csv` to `FOLDER`, and the `status` step of each MCMC writes a summary there. Copy the new numbers to `limits/` and `mcmc/mcmc_limits.csv`, then run:

```bash
python code/final_tables.py --write      # fits F and writes the corrected limits to figures/data/
```

**Resources.** Without `--root`, the scripts use `/opt/pbh_recast`. DarkHistory loads about 13 GB of tables, which the workers share, and each worker needs additional memory. MCMC run 2 starts 24 chains with 3 threads each (`--threads`). A run stops after 72 hours (`--max-hours`) and can be continued.

## Files

<p align="center">
  <img src="docs/images/data_flow.png" width="860" alt="Diagram that links each run script to its result table, plot data and figure of the paper">
</p>

| Path | Content |
|---|---|
| `code/pbhrecast_v8.py` | Main module with all steps of the pipeline |
| `code/run_scan.py`, `code/run_darkphoton.py` | The two scans |
| `code/run_mcmc2.py`, `run_mcmc3.py`, `run_mcmc4.py`, `pbh_classy.py` | MCMC runs 2 to 4 (14 of the 20 points) and the CLASS wrapper for Cobaya |
| `code/final_tables.py` | Fit of the correction factor and final tables |
| `code/first_run/` | MCMC run 1 (8 cases, 6 of them used in the paper) and the accuracy test. They use the older module `pbhrecast_v7.py`, without the emission of τ leptons |
| `code/test_ionisation_feedback.py` | Test of the channel fractions with the ionisation changed by the PBHs. After `run_scan.py`: `python code/test_ionisation_feedback.py FOLDER` |
| `limits/` | Limit tables of the scans and of the accuracy test |
| `mcmc/` | Summary of the 20 MCMC limits, and the chains and settings of runs 2 to 4. The chains of run 1 are not included |
| `figures/` | Plot data, plotting scripts and figures (figure A1 here is figure 7 of the paper). The data of figures 1 and 2 come from histories that are not included |
| `docs/` | Diagrams and pictures of this page |

`pbhrecast_v8.py` also has functions for axion-like particles and for the 21-cm signal. They were not used for the results of the paper.

## Tables

**Case names.** `SM`: Standard Model emission only. `DR_scalar_N100`: 100 massless real scalars. `DR_fermion_N…` and `DR_vector_N…`: number of degrees of freedom, so a Weyl fermion or a massless vector counts as two. `DP_5MeV_tau5e10`: dark photon mass and lifetime in seconds. `DP_5MeV_late` (MCMC run 1): 5 MeV and 5.4×10⁸ s.

| Column | Meaning |
|---|---|
| `mass_loss` | `gradual` (main results) or `abrupt` quark–hadron switch |
| `M`, `M_g` | Initial PBH mass in grams |
| `z_evap` | Redshift at which the PBH has evaporated |
| `visible` | Fraction of the initial mass released as photons, electrons and positrons |
| `late_fraction` | Fraction of the visible energy released after *z* = 3000 |
| `eps` | Kinetic mixing of the dark photon |
| `f95`, `f95_fast` | Fast limit **without** the correction factor (in `mcmc_limits.csv`, `f95` is the MCMC limit) |
| `correction` | Correction factor *F*(*z*<sub>evap</sub>) |
| `f95_corrected` | Final fast limit, as used in the paper |
| `over_SM` | Ratio of the uncorrected limits, with and without dark emission |
| `beta_prime_95` | Limit as a mass fraction at formation, without the correction factor |
| `f95_FIRAS*` | Limit from the spectral distortions, for \|μ\| < 9×10⁻⁵ and \|y\| < 1.5×10⁻⁵ |
| `BBN_SM_holes` | Published BBN limit for SM emission |
| `err`, `R` | Statistical error of the MCMC limit from the scatter between chains (3–5% is realistic for all points), and the Gelman–Rubin *R* − 1 |

> [!IMPORTANT]
> The tables in `limits/` hold the uncorrected fast limits. Use `f95_corrected` in `figures/data/` for the limits of the paper.

| `status` | Meaning |
|---|---|
| `ok` | Limit computed, with at least 75% of the visible energy released after *z* = 3000. Cases with *z*<sub>evap</sub> < 25 are outside the range of the correction and are not used in the paper |
| `ok+early_injection_unreliable` | Less than 75% of the visible energy is released after *z* = 3000. For massless species these limits are not used in the paper. For the dark photon they are used, because the late decays set the limit. They are conservative, since the energy that is left out could only make them stronger |
| `evaporates_before_z3000`, `gone_before_z3000_no_CMB_limit` | The PBH evaporates before *z* = 3000, so there is no limit |

**Published limits.** These files in `figures/data/` were read from figures in the literature. Please cite the original papers when you use them:

| File | Source |
|---|---|
| `published_CMB_Acharya2020.csv`, `published_BBN_Acharya2020.csv` | [arXiv:2002.00898](https://arxiv.org/abs/2002.00898) |
| `published_FIRAS_Acharya2019.csv` | [arXiv:1912.10995](https://arxiv.org/abs/1912.10995) |
| `published_CMB_Stocker2018.csv` | [arXiv:1801.01871](https://arxiv.org/abs/1801.01871) |
| `published_CMB_Lucca2019.csv` | [arXiv:1910.04619](https://arxiv.org/abs/1910.04619) |
| `published_CMB_Yin2026.csv` (converted from a mass fraction at formation) | [arXiv:2602.06794](https://arxiv.org/abs/2602.06794) |
| `published_gamma_Arbey2019.csv` (not plotted) | [arXiv:1906.04750](https://arxiv.org/abs/1906.04750) |
| `fradette2014_fig1_regions.csv` | [arXiv:1407.0993](https://arxiv.org/abs/1407.0993) |

## Assumptions and limits

- PBHs without spin or charge that all have the same initial mass. The dark sector is not populated in the early Universe.
- The emission of quarks and gluons near the QCD scale is the largest uncertainty. The abrupt switch changes the SM limit by up to a factor of three.
- The fast limits have a typical error of 6% after the correction, and the largest is 19%. The correction was calibrated with SM emission, scalars and the dark photon with the gradual switch, and is assumed to hold for fermions, vectors and the abrupt switch.
- DarkHistory runs with the standard ionisation history. The effect of the changed ionisation on the total deposited energy is not included.
- Other tables for the channel fractions make the limits 18–35% stronger.
- The SM limits differ from published ones, for example by factors of up to 2.6 from Acharya & Khatri at the masses that they list. Part of the difference is not explained.
- Energy released before *z* ≃ 3000 is treated as heat. Protons and antiprotons are not included.

The paper gives the size of each effect where it was tested.

## Citation

If you use this repository, please cite the paper:

> C. J. Ouseph, *CMB limits on evaporating primordial black holes with dark-sector emission* (2026). arXiv number to be added.

GitHub also shows this entry under "Cite this repository" (`CITATION.cff`). Please cite the public codes as well:

| Code | Reference |
|---|---|
| BlackHawk | [arXiv:1905.04268](https://arxiv.org/abs/1905.04268), [arXiv:2108.02737](https://arxiv.org/abs/2108.02737) |
| Hazma and PYTHIA (used in BlackHawk) | [arXiv:1907.11846](https://arxiv.org/abs/1907.11846), [arXiv:1410.3012](https://arxiv.org/abs/1410.3012) |
| DarkHistory | [arXiv:1904.09296](https://arxiv.org/abs/1904.09296) |
| CLASS | [arXiv:1104.2933](https://arxiv.org/abs/1104.2933) |
| HyRec | [arXiv:1011.3758](https://arxiv.org/abs/1011.3758), [arXiv:2007.14114](https://arxiv.org/abs/2007.14114) |
| *Planck* 2018 likelihoods | [arXiv:1907.12875](https://arxiv.org/abs/1907.12875), [arXiv:1807.06210](https://arxiv.org/abs/1807.06210) |
| planck-lite-py | [arXiv:1909.05869](https://arxiv.org/abs/1909.05869) |
| Cobaya | [arXiv:2005.05290](https://arxiv.org/abs/2005.05290) |

## Acknowledgements

The calculations used the high-performance computing facilities of the National Tsing Hua University, Taiwan. This work is based on observations obtained with *Planck* (<http://www.esa.int/Planck>), an ESA science mission with instruments and contributions directly funded by ESA Member States, NASA, and Canada.

## License and contact

The code and tables of this repository are released under the [MIT License](LICENSE). The external codes and the published limits belong to their authors and have their own conditions.

C. J. Ouseph · [ORCID 0000-0001-8410-0911](https://orcid.org/0000-0001-8410-0911) · [ouseph444.github.io](https://ouseph444.github.io). For questions, please open an issue.
