# Changelog

## 1.1.0 (2026-12-30)

The version used in the paper. Archived at Zenodo:
[10.5281/zenodo.25811574](https://doi.org/10.5281/zenodo.25811574).

- Column differences: one isotherm for the four columns (the same resin) and an external porosity per column (mean 0.376
  fixed, deviations estimated) instead of a factor per column on the isotherm; bed length 313 mm (mean measured bed height)
  instead of 305 mm.
- All parameter sets re-estimated locally from their version 1.0.0 values, converted to the new parametrization with the
  same retention volume of every column (`porosity.py`, `estimate.py fit <set>`, `estimate.py collect`). The version 1.0.0
  sets are kept in `estimates/parameter_sets_v1.json`.
- New parameter set `free`: the best end point of the multi-start search (volumes of the column fittings free), re-estimated
  in the same way; its station runs replace the outputs that version 1.0.0 kept in `records.json`, and so do those of the
  modified Langmuir estimate and of the validation estimate (records `langmuir_outputs_20261220` and
  `vattfree_outputs_20261223` removed; `fig_validation` (c) and the validation numbers from the re-estimated set,
  `station.py B validation`).
- The initial state of the plant history is simulated with the new bed length.
- Model stated with local equilibrium; the fast linear driving force of the kernel is checked (`station.py km`).
- `estimate.py samples` (objective and HPLC samples of every set), station cases for any set (`station.py <case> <set>`).
- SI check of the plant history: `plant.py history` splits the change of the objective into its RI and HPLC parts.
- SI comparison of the isotherms: share of the Langmuir term at the feed concentration and its selectivity (`j5-qs-pct`,
  `j5-Hsel`), with a check that the modified Langmuir estimate describes the data no better than the linear one.
- SI table of the parameters: porosity deviations in the order of the physical columns 1-4 (as in the main-text table),
  minus signs typeset; factor table: "four equal columns (mean porosity)".
- `estimates/estimation_runs.json`: the summaries of the estimation runs (written by `estimate.py collect`), so that
  `make_numbers.py` no longer needs `results/estimate_<set>.json` and `run_all.py` runs from a fresh copy.
- README: the figure and table numbers of the restructured paper.

## 1.0.0

First public release, accompanying the manuscript for the Journal of Chromatography A. Archived at Zenodo:
[10.5281/zenodo.25749846](https://doi.org/10.5281/zenodo.25749846).

- Curated data of the campaign of December 2026 (operating history, RI at 1 Hz, HPLC, chromatograms, predictions written on
  site) and of the earlier campaign on the same unit (2025).
- Parameter estimates of the station model and of the alternative estimates discussed in the paper.
- Code that reproduces every model number (`output/numbers.tex`), generated table and figure of the paper and its
  Supplementary Material (`run_all.py`), with checksums of the outputs used in the paper.
- Licences: MIT for the code, CC BY 4.0 for the data, estimates and outputs.
