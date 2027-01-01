# Partial feed in a simulated moving bed with one column per zone

**Data and code for the paper**

> T. Svoboda, C. Hamel, S. Henke, S. Gillarová, M. Sluková: *Partial feed raises the extract purity of a simulated moving bed
> with one column per zone: low-resolution separation of galactose and mannose on an anion-exchange resin.*
> Manuscript for the Journal of Chromatography A.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25749845.svg)](https://doi.org/10.5281/zenodo.25749845)

![Graphical abstract](output/figures/graphical_abstract.png)

Galactose and mannose (selectivity about 1.03) were separated on a laboratory simulated moving bed (SMB) unit with four
columns, one per zone. With constant feed, the extract purity reached a ceiling of about 70 % mannose (feed 60.2 %); with the
same feed supplied only in the first half of each switching period (partial feed), it rose to 80 %. A model of the unit,
estimated directly from the plant data, explains why: at the switch, the column that moves from zone III to zone II carries a
near-feed mixture towards the extract unless partial feed has moved the last feed away from its inlet.

This repository holds what is needed to check and reproduce the paper: the curated measurements of the campaign, the parameter
estimates, and the scripts that compute every model number, table and figure of the paper and its Supplementary Material.

## Contents

```
README.md             this file
DATA.md               data dictionary: every data file and column
CITATION.cff          how to cite this repository
run_all.py            runs every step in order and compares output/ with output/SHA256SUMS
requirements.txt      Python packages, at the versions used for the paper
code/                 model, objective, simulations, figures, numbers
data/                 curated measurements (CSV, JSON)
estimates/            parameter estimates and summaries of the estimation runs
output/               numbers.tex, tables/*.tex, figures/*.pdf|png as used in the paper, plus SHA256SUMS
MANIFEST              SHA-256 and size of every file of the release
LICENSE               MIT licence of the code
LICENSE-DATA          CC BY 4.0 licence of the data, estimates and outputs
CHANGELOG.md          release history
```

`results/` (intermediate results) is written by `run_all.py` and is not part of the repository.

## Quick start

Python 3.12 and the packages of `requirements.txt`:

```
python -m pip install -r requirements.txt
python run_all.py                     # about 100 min on 12 cores
python run_all.py --check-estimates   # also evaluates the objective at every parameter set
```

`run_all.py` overwrites `output/` and finally reports which files differ from the checksums of the version used in the paper.
The environment variable `NW` sets the number of worker processes (default: number of cores − 1). Every step is a separate
script in `code/` and can be run alone from that folder in the order of `run_all.py`; later steps read the `results/` of
earlier ones.

The parameter estimation is not part of `run_all.py` (about 16 h on 12 cores in all). It follows a protocol fixed before the
runs (`code/protocol.py`; paper Section 3.3, Supplementary Material Section "Estimation protocol"):

```
cd code
NW=11 python protocol.py screen       # objective at 256 points of a scrambled Sobol sequence over the bounds
python protocol.py local 0            # ... local 10: trust-region least squares from the 10 best points and the box centre
python protocol.py collect            # estimates/protocol.json (PROTOCOL_OBJ=Jc: the constant-feed data, protocol_const.json)
PROTOCOL_CASE=free python protocol.py refine   # alternative formulations: vout_0p5, vout_2p0, free, langmuir, langmuir_const
python protocol.py register           # estimates/parameter_sets.json and estimates/protocol_refine.json
```

The station model has 20 parameters (`estimate.B_ALL`); the column fittings are fixed by the plumbing (V_in = 0,
V_out = 1.0 mL). The porosity of each column from its own 2025 pulse (`pulses.py stage1`) enters the objective as a weak
prior. `run_all.py` evaluates the end points of the local runs (`protocol.py ends`: predicted purity of every end point within
a rise of the objective by 1) and the identifiability of the estimate (`identify.py`: collinearity indices, cluster-robust
standard errors, standard errors of the predictions).

## From the paper to the files

Every number of the text that comes from the model or from a computation on the data is a macro `\Nv{key}` defined in
`output/numbers.tex` (written by `code/make_numbers.py`); measured values that need no computation are typed in the text.

| Paper | File in `output/` | Script |
|---|---|---|
| Fig. 1, scheme of the unit and feed modes | `figures/fig_scheme` | `figs_paper.py` |
| Fig. 2, constant against partial feed | `figures/fig_feed_modes` | `figs_paper.py` (data: `plant.py`) |
| Fig. 3, purity against recovery, batch benchmark | `figures/fig_purity_recovery` | `figs_paper.py` (data: `station.py`) |
| Fig. 4, mechanism | `figures/fig_mechanism` | `figs_paper.py` (data: `plant.py`, `station.py`) |
| Fig. 5, cost of the adverse factors | `figures/fig_factors` | `figs_paper.py` (data: `station.py`) |
| Table 2, parameters of the station model | `tables/tab_params.tex` | `make_numbers.py` |
| Table 3, full-cycle samples of the long run: HPLC and model | `tables/tab_fullcycle.tex` | `make_numbers.py` (data: `plant.py`, `estimate.py samples`) |
| Table 4, SMB and batch elution | `tables/tab_batch.tex` | `make_numbers.py` |
| Graphical abstract | `figures/graphical_abstract` | `fig_graphical_abstract.py` |
| Fig. S2, plant RI of the whole campaign | `figures/figS_longrun_all` | `fig_longrun.py` (data: `longrun.py`) |
| Fig. S3, predictions made on site | `figures/fig_onsite` | `figs_paper.py` |
| Fig. S4, purity–recovery curves of the adverse factors | `figures/figS_factor_curves` | `figs_paper.py` (data: `station.py`) |
| Fig. S5, single-column pulses | `figures/figS_pulsecheck` | `figs_paper.py` (data: `pulses.py`) |
| Figs. S6 and S7, HPLC chromatograms, full runs | `figures/figS_hplc`, `figS_hplc_full` | `hplc.py` |
| Tables S4–S12 and S14 | `tables/tab_samples`, `tab_s_history`, `tab_obj`, `tab_bounds`, `tab_s_protocol`, `tab_s_ident`, `tab_s_alt`, `tab_points`, `tab_onsite`, `tab_factors` | `make_numbers.py` (data: `protocol.py`, `identify.py`, `station.py`) |
| Table S15, approach to the true moving bed | numbers `tmb-*` in `numbers.tex` | `further.py`, `make_numbers.py` |
| Table S16, response of the extract RI detector | `tables/tab_rigain.tex` | `ri_gain.py` |
| Tables S17 and S18, fractions within the period | `tables/tab_vials_ext.tex`, `tab_vials_raf.tex` | `weekend.py` |
| Table S19, porosity of the columns from their single-column pulses | `tables/tab_s_pulses.tex` | `make_numbers.py` (data: `pulses.py stage1`) |
| Table S20, checks of the HPLC evaluation | `tables/tab_hplc_checks.tex` | `hplc.py` |

Table 1 (operating phases), Tables S1–S3 (mass balances, samples and events of the phases, use of the samples in the
estimation), Table S13 (simulation cases) and the photographs of the unit (Fig. S1) are not generated; the measured values
in them are those of `data/`.

## Code

| Script | Does | Paper section |
|---|---|---|
| `kernels.py` | numba kernels: one column (equilibrium dispersive model; local equilibrium through a fast linear driving force), the ring of four columns | 2 |
| `model.py` | unit model: column fittings and zone-fixed volumes, switching, periods | 2 |
| `objective.py` | plant history, curated data, objective `J` (and `J_c`, its constant-feed part) | 3 |
| `estimate.py` | parameters and their bounds; objective at the stored estimates (`check`); HPLC samples of every set (`samples`) | 3 |
| `protocol.py` | estimation protocol: Sobol screening, local trust-region runs, their end points, alternative formulations, parameter sets | 3.3, SI |
| `identify.py` | identifiability: sensitivities, collinearity indices, cluster-robust standard errors, standard errors of the predictions | 3.3, SI |
| `common.py` | paths, parameter sets, result I/O, process pool | |
| `plant.py` | the plant history simulated: model against RI and HPLC, cyclic steady state, settling, feed outage, profiles within the period, simplifications of the history | 3, 6.1–6.3 |
| `station.py` | the station model at cyclic steady state: feed modes, adverse factors, ideal units with 4–8 columns, batch elution, re-optimisation, scaling of flow rates and switching time, other estimates | 4, 6.4–6.7 |
| `further.py` | further simulations: approach to the true moving bed (8–32 columns), partial extract withdrawal and partial discard, plate height proportional to the velocity | 6.4, 6.6, 6.7, SI |
| `pulses.py` | single-column pulses of 2025: porosity of each column (prior of the estimate), test at a second flow rate, path and dispersion; physical constants of every parameter set | 3.2, SI |
| `longrun.py`, `ri_gain.py` | plant RI of the whole campaign; response of the extract RI detector against HPLC | SI |
| `hplc.py`, `weekend.py` | HPLC evaluation and its checks; vials analysed after the campaign | 5, SI |
| `figs_paper.py`, `fig_longrun.py`, `fig_graphical_abstract.py`, `style.py` | figures | |
| `make_numbers.py` | `numbers.tex` and the generated tables | |

## Data

The measurements come from a campaign of 78 h on a CSEP C9116 unit (KNAUER) at the Otto von Guericke University Magdeburg,
15–18 December 2026, and from an earlier campaign on the same unit and columns (2025). The repository holds the curated data
that enter the computations: the operating history per switching period, the RI signals of the extract and raffinate
(1 Hz), the HPLC results of all samples, the chromatograms shown in the Supplementary Material, the predictions written on
site, and the data of the earlier campaign. Every file and column is described in [DATA.md](DATA.md).

Not included: raw instrument exports (pump, pressure, temperature and valve logs), the control software and its
configuration, HPLC injections other than those listed in `data/hplc/chromatograms.csv`, and photographs.

## Reproducibility

- The numerical kernels are compiled with numba (`fastmath`). `run_all.py` compiles them once in a process of its own; later
  steps load them from the numba cache (`code/__pycache__`). A kernel compiled in the process that uses it can differ in the
  last digits.
- With the package versions of `requirements.txt` on x86-64, `numbers.tex`, the tables and the PNG figures were reproduced
  byte for byte from a fresh copy. Other versions of numpy, scipy or numba can change the last digits of the simulations,
  and hence possibly a rounded digit in `numbers.tex`. Figures also depend on matplotlib and the installed fonts
  (Times New Roman; without it matplotlib falls back to another serif font). PDF figures carry no creation date.
- `MANIFEST` and `output/SHA256SUMS` hold SHA-256 checksums; `.gitattributes` keeps every file byte for byte.

## Citation

Please cite the paper (reference and DOI to follow) and this repository, archived at Zenodo: all versions
[10.5281/zenodo.25749845](https://doi.org/10.5281/zenodo.25749845), where each version has its own DOI. The paper uses
version 1.2.0 (estimation protocol; see `CHANGELOG.md`),
[10.5281/zenodo.25874287](https://doi.org/10.5281/zenodo.25874287). Earlier versions: 1.1.0,
[10.5281/zenodo.25811574](https://doi.org/10.5281/zenodo.25811574); 1.0.0,
[10.5281/zenodo.25749846](https://doi.org/10.5281/zenodo.25749846). GitHub shows the citation of the repository from
`CITATION.cff`.

## Licence

- Code (`run_all.py` and `code/`): MIT licence, see [`LICENSE`](LICENSE).
- Data, parameter estimates and outputs (`data/`, `estimates/` and `output/`): Creative Commons Attribution 4.0
  International (CC BY 4.0), see [`LICENSE-DATA`](LICENSE-DATA).

## Contact

Tomáš Svoboda, University of Chemistry and Technology Prague, Department of Carbohydrates and Cereals. Questions about the
code or the data: please open an issue in this repository.
