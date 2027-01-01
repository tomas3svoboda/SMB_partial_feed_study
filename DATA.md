# Data dictionary

All files are plain CSV or JSON. Numbers are written with full precision (Python `repr`), so the code reads exactly the
values the paper's computations used. Time stamps are local plant time (CET, UTC+1). Units: flow rates in mL/min,
concentrations in g/L, times as stated in the column name. RI signals are raw detector values in nRIU, or divided by
1000 (µRIU) where stated.

## data/plant

- **history.csv**: the plant history as simulated, one row per switching period (308 periods, 15–18 Dec 2026).
  `phase` (operating phase), `loop` (closed, open, or opened during the period), set values `QII`, `QIV`, `QI`
  (or `QE` in the first phases), feed flow rate per quarter of the period `QF_q1`–`QF_q4`, switching time `tstar_min`.
  The model applies the fitted calibration factors: `QII` × f_II, and `QIV` × the factor named in `QIV_factor`
  (`fIV`, `fIV2`, or `k` = f_IV2/1.048). Where `QE` is empty, Q_E = Q_I − f_II·Q_II. Feed during the outages is the
  weighed feed per period. The history shortens the long holds of phases 2 and 6 (20 of 52 and 45 of 74 periods) and leaves out
  phase 5, three periods of phase 1 after Ext 3 and the short pump stops; its period index modulo 4 is the valve position
  (0 = valve 1) from period 16 on. `plant.py history` simulates the logged operation with all of these and compares
  (results/review_history.json).
- **ri_periods.csv**: plant RI (extract `RI_E`, raffinate `RI_R`) of the periods in the objective, in µRIU, on a grid of time
  after the switch `t_min`. Values come from the 1 Hz RI log: divided by 1000, a 9-point moving mean, interpolated to the
  grid. `nan` marks grid points outside the period.
  - set A (24 periods between 12 and 56; 15–16 Dec): periods located from their start and length; extract offset
    subtracted: none on 15 Dec, 0.50 µRIU on 16 Dec morning, 0.54 µRIU from period 48 (afternoon);
  - set B (8 periods between 74 and 119; 16 Dec evening and the first partial-feed point): periods from the valve
    switches without the first and last 8 s; extract offset 0.54 µRIU;
  - set C (24 periods between 148 and 307; 17–18 Dec): the four periods of the cycle of each extract sample (`sample`;
    `valve` = valve position during the period), as set B but without an offset; the objective uses each period
    relative to its minimum.
- **step_exp1.csv**: raffinate RI [µRIU] of the step test before the campaign (14 Dec), baseline subtracted, against time [h].
- **ri_campaign.csv**: the 1 Hz RI log of the whole campaign as recorded, per run (`run`, `t_run_s` from the start of the run,
  raw extract and raffinate values in nRIU). Used for the long-run figure and the RI response (`longrun.py`, `ri_gain.py`).
- **switches.csv**: valve switches of each run: plant clock time, run time [s], valve position.
- **balances.csv**: feed and extract balance readings [g] at the start and end of the Ext 15 cycle (18 Dec).
- **onsite_predictions.csv**: for every full-cycle extract sample of the campaign, the last prediction of its mannose purity [%]
  written in the laboratory notebook before the HPLC result was known: time of writing (`recorded`), the model then in use
  (`model`, see onsite_models.csv), the model range (`pred_lo`, `pred_hi`; isotherm fixed and re-estimated), the range
  corrected by the offset from preceding samples (`offs_lo`, `offs_hi`), and an earlier prediction by another model where one was
  written (`early_*`). Empty: not written. The measured purity is taken from data/hplc/samples.csv.
- **onsite_models.csv**: the models used on site: when they were estimated, isotherm, data used.
- **onsite_decisions.csv**: the model results on which three operating decisions were based (feed mode, zone II flow rate,
  last pair of runs), as written in the notebook: purity [%] with the isotherm fixed (`pur_lo`) and re-estimated (`pur_hi`),
  mannose recovery [%].

## data/hplc

- **samples.csv**: HPLC results [g/L] of galactose and mannose as used: `term` names the part of the objective
  (`j2` 15–16 Dec, `j3` 16 Dec evening and 17 Dec morning, `j5` 17–18 Dec), a zone IV sample compared but not fitted
  (`check`), or the held-out tests (`test`: Ext 13, Raf 9, Ext 15).
- **weekend.csv**: vials analysed after the campaign (18–20 Dec): Gal, Man, sum [g/L], purity [%], `rms` of the fit, `bad`
  (1 = rejected for a measurement reason).
- **chromatograms.csv**, **chromatograms/*.csv**: the 32 chromatograms of the Supplementary Material section "HPLC chromatograms"
  (templates, weighed mixture, standards, feed, campaign injections with their duplicates), over the whole run of 35 min:
  time [s] at 0.2 s and the raw detector signal in nRIU. `file` is the name of the original data-system file.

## data/earlier

Experiments of 2025 on the same unit and columns: **runs_2025.csv** (operating points, feed, HPAEC extract purity [%] and
total [g/L] of two SMB runs, part of the objective), **pulses_2025.csv** (HPAEC of the fractions of the single-column pulses
P1–P5; flow rate, time [min], Gal, Man [g/L]), **pulse_areas_2025.csv** (fitted peak areas [g/L·min]) and
**pulse_conditions_2025.csv** (per pulse: column, set and weighed flow rate [mL/min], duration of the feed pulse [min]). The
porosity of each column is estimated from its own pulse (P3, P2, P5, P4 for columns 1–4) at the weighed flow rate; P1
(column 3 at the higher flow rate) is the test.

## data/model

**base_params.json**: fixed parameters of the model before estimation (column volumes `Vs` [mL], column order `RPERM`, and
the parameters that the estimates replace).

## estimates

- **parameter_sets.json**: the parameter sets: `paper` (the station model of the paper), `validation` (estimated without the
  partial-feed data), `langmuir` (modified competitive Langmuir isotherm), `langmuir_const` (the same without the partial-feed
  data), `vatt_0p5`, `vatt_2p0` (other fixed volumes of the column fittings), `free` (best end point of the multi-start
  formulation, volumes of the column fittings estimated). Each with its source, objective, feed, objective value `J`, the fixed
  volumes of the column fittings `fixed` (`VDN` = V_in, `VDO` = V_out [mL]; empty when estimated), and the parameters `d`:
  factors on the base model, extra-column volumes [mL], and `e0`..`e3`, the deviations of the external porosity of the
  columns from the mean 0.376 (sum zero; model column j carries e_i with i = `RPERM[j]`; in the order of the
  physical columns 1–4 of the paper: `e2`, `e1`, `e0`, `e3`).
- **protocol.json**, **protocol_const.json**: the estimation protocol of the station model and of the estimate without the
  partial-feed data (`protocol.py collect`): settings (parameter names and bounds scaling, Sobol points and seed, number of
  starts, steps, budgets, the criterion `DF_SAME`), the screening (best and median objective), every local run (start, start
  and end objective, reason for the end, evaluations, minutes, end point `u` scaled to the bounds, distance from the best),
  the best end point, and the spread of the runs at the same optimum.
- **protocol_refine.json**: the runs of the alternative formulations (`protocol.py refine`: `vout_0p5`, `vout_2p0`, `free`,
  `langmuir`, `langmuir_const`): start, end objective, reason for the end, evaluations, objective per iteration.
