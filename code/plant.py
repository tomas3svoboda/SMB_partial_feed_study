"""Simulations of the plant with the paper model (paper Sections 6.1, 6.2, 6.4 and the SI). Simulation only.
  fig_data   the plant history with the paper model: model at every sample, RI cycles, per-period outlet statistics -> results/fig_data.pkl
             (+ results/sim_E.json: Bo x2 / x4 rows of the factor study from the converged grid, N_x 750, station.py grid)
  css        cyclic steady state at the set values of every extract sample, model at the sampling time, all terms of the objective,
             RI amplitude ratio per cycle -> results/review_css.json
  settle     step from the CSS at the set values of one sample to those of another: time until the cycle purity stays within 0.5 point
             of its new CSS -> results/review_settle.json
  outage     feed of the last period of the 16 Dec feed outage (pump de-aired, purge mostly to waste): 0.361 (history), 0.276, 0.30 mL/min
             -> results/outage_sens.json
  profiles   liquid concentration in the four columns at CSS (zone II 1.970, constant / partial feed), snapshots within the last
             period -> results/profiles.npz
  history    sensitivity of every sample to the simplifications of the simulated plant history (warm start, omitted phase 5 and
             pump stops, shortened holds) -> results/review_history.json
python plant.py fig_data|css|settle|outage|profiles|history"""
import os, sys, pickle
import numpy as np
import model as Mo
import objective as O
from common import BASE, REAL, SETS, PAPER_CF, RES, params, rj, wj, pool

TP = O.TP; ON = np.array([2., 2., 0., 0.]); pu = O.pu
SAMPLES = {  # name: (zone II before f_II, feed profile [mL/min per quarter], Q_IV) at the set values of the sample
    "Ext_9": (1.868, ON * .198, 1.362), "Ext_10": (1.945, ON * .198, 1.350), "Ext_11": (1.945, np.ones(4) * .202, 1.350),
    "Ext_12": (1.945, ON * .198, 1.350), "Ext_13": (1.945, ON * .198, 1.350), "Ext_14": (O.Q2_197, ON * .198, 1.350),
    "Ext_15": (O.Q2_197, np.ones(4) * .202, 1.350)}


def per_period(out):
    """start [min], length [min], extract and raffinate flow-time mean Gal/Man [g/L], min and max of the extract and raffinate total"""
    T0 = np.cumsum([0] + [o[0] for o in out]); rows = []
    for i, (T, t, a) in enumerate(out):
        w = np.diff(t, prepend=0.); w = w / w.sum()
        e, r = a[:, 0] + a[:, 1], a[:, 2] + a[:, 3]
        rows.append((T0[i], T, *(w @ a[:, :4]), e.min(), e.max(), r.min(), r.max()))
    return np.array(rows)


def fig_data():
    d = params(); s = O.score(d, True, cf=PAPER_CF); out = s["out"]; T0 = np.cumsum([0] + [o[0] for o in out]); HP = O.DAT["HP"]
    # HPLC samples of 15-17 Dec that enter through the blocks 1 and 2 of the objective: measured and model
    HPX = {n: tuple(map(float, v)) for n, v in HP["j2"].items()} | {n: tuple(map(float, v)) for n, v in HP["j3"].items() if n not in HP["j5"]}
    MX = {n: np.asarray(s["H2"][n] if n in HP["j2"] else s["N3"][n]) for n in HPX}
    keep = {i: (float(T0[i]), out[i][0], out[i][1], out[i][2]) for r in ((255, 263), (276, 286), (300, 308)) for i in range(*r)}
    res = dict(tag="linear", CF=list(PAPER_CF), d=d, M={k: np.asarray(v) for k, v in s["M"].items()}, HP=HP["j5"], TEST=HP["test"], HPX=HPX, MX=MX,
               o25=s["o25"], er=s["er"], mo={n: [np.asarray(x) for x in v] for n, v in s["mo"].items()}, D={n: O.DAT["D5"][n] for n in O.RIC5},
               g=np.asarray(O.G5), G=d["G"], RIC=dict(O.RIC5), periods=keep, TP=TP, QE7=2.335 - O.Q2_197 * d["fII"], QE=2.335 - 1.868 * d["fII"],
               Vt=d["Vt"], Vm=d["Vm"], per=per_period(out), J=float(s["J"]))
    pickle.dump(res, open(os.path.join(RES, "fig_data.pkl"), "wb"))
    E = rj("paper_sims_E"); G_ = rj("review_grid")["rows"]        # Bo x2 and x4: with N_x 187 the cell Peclet number exceeds 2
    new = [dict(r, tag={"Bo x2": "Bo x2.0", "Bo x4": "Bo x4.0"}[r["tag"]]) for r in G_ if r["tag"] in ("Bo x2", "Bo x4") and r["nx"] == 750 and r["vdt"] == "default"]
    E["rows"] = [r for r in E["rows"] if r.get("tag") not in ("Bo x2.0", "Bo x4.0")] + new; E["bo_grid_nx"] = 750; wj("sim_E", E)
    print("fig_data: J", round(s["J"], 4), "periods", len(out))


def css_one(name):
    d = params(); q2, qf, q4 = SAMPLES[name]; k = d["fIV2"] / 1.048; f2 = d["fII"]
    out = O.sim(d, [("closed", q2 * f2, q4 * k, 2.335 - q2 * f2, qf, TP)] * 88, None, PAPER_CF); m = Mo.avg(out, 84, 0, 4 * TP - .02); QE = 2.335 - q2 * f2
    return dict(name=name, pur=100 * m[1] / (m[0] + m[1]), tot=float(m[0] + m[1]), rec=100 * m[1] * QE / (float(np.mean(qf)) * PAPER_CF[1]), cf=list(map(float, PAPER_CF)))


def breakdown():
    """all terms of the objective at the paper model"""
    d = params(); s = O.score(d, True, cf=PAPER_CF); ex, rf, h2, r3, a3, h3, N3 = (s[k] for k in ("ex", "rf", "h2", "r3", "a3", "h3", "N3"))
    prior = .05 * sum(((d[n] - s0) / sd) ** 2 for n, s0, sd in O.PRIOR if n in d)
    T = {"2: extract RI per period 15-16 Dec": float(np.mean([(v / (.1 if i >= 48 else .2)) ** 2 for i, v in ex.items()])),
         "2: raffinate RI 15-16 Dec (x0.5)": float(.5 * np.mean([(v / 25) ** 2 for v in rf.values()])),
         "2: HPLC 15-16 Dec (clip 8)": float(np.mean([np.minimum(np.abs(x), 8) ** 2 for v in h2.values() for x in v])),
         "prior": float(prior),
         "3: extract RI 16 Dec evening + 17 Dec pulsed (x2)": float(2 * np.mean([(v / .8) ** 2 for v in r3.values()])),
         "3: raffinate RI (x0.5)": float(.5 * np.mean([(v / 40) ** 2 for v in a3])),
         "3: HPLC Ext_7, Raf_4, Ext_9 (x2, clip 10)": float(2 * np.mean([np.minimum(np.abs(x), 10) ** 2 for v in h3.values() for x in v])),
         "5: HPLC 17-18 Dec (x2, clip 10)": float(2 * np.mean([np.minimum(np.abs(x), 10) ** 2 for v in s["h"].values() for x in v])),
         "5: extract RI cycles (x2)": float(2 * np.mean([(s["er"][n] / .8) ** 2 for n in O.RI_FIT])),
         "5: raffinate RI cycles (x0.5)": float(.5 * np.mean([(s["ra"][n] / 40) ** 2 for n in O.RI_FIT])),
         "5: 2025 runs": float(np.mean([((a - mp) / 2.) ** 2 + ((b / mt - 1) / .15) ** 2 for a, b, mp, mt in s["o25"].values()])),
         "5: step experiment (x0.5)": float(.5 * (s["exp1"][1] / 25) ** 2)}
    clipped = dict(j2=int(sum(abs(x) >= 8 for v in h2.values() for x in v)), j3=int(sum(abs(x) >= 10 for v in h3.values() for x in v)),
                   j5=int(sum(abs(x) >= 10 for v in s["h"].values() for x in v)))
    n_res = dict(j2_hplc=2 * len(h2), j3_hplc=2 * len(h3), j5_hplc=2 * len(s["h"]), j2_ri_periods=len(ex), j3_ri_periods=len(r3), j5_ri_cycles=len(O.RI_FIT))
    big = {k: v for k, v in {**{f"j2 {n}": v for n, v in h2.items()}, **{f"j3 {n}": v for n, v in h3.items()}, **{f"j5 {n}": v for n, v in s["h"].items()}}.items() if max(map(abs, v)) > 3}
    z = lambda y: y - np.nanmin(y); amp = {}                     # RI amplitude ratio per cycle: measured swing / (G x model swing)
    for n in O.RIC5:
        a = [np.nanmax(z(y[0])) / (d["G"] * np.nanmax(z(m[0]))) for m, y in zip(s["mo"][n], O.DAT["D5"][n])]; amp[n] = float(np.mean(a))
    at_time = {n: dict(pur=pu(s["M"][n]), tot=float(sum(s["M"][n]))) for n in ("Ext_10", "Ext_11", "Ext_12", "Ext_13", "Ext_14", "Ext_15")}
    at_time["Ext_9"] = dict(pur=pu(N3["Ext_9"]), tot=float(sum(N3["Ext_9"])))
    return dict(J=float(s["J"]), terms=T, sum_terms=float(sum(T.values())), prior_terms=s["prior"], clipped=clipped, n=n_res,
                large_residuals={k: [round(x, 2) for x in v] for k, v in big.items()}, ri_amp_ratio=amp, at_time=at_time)


STEPS = [("constant -> partial, 1.930", "Ext_11", "Ext_13", "partial"), ("partial -> constant, 1.930", "Ext_13", "Ext_11", "constant"),
         ("partial, 1.850 -> 1.930", "Ext_9", "Ext_13", "partial"), ("partial, 1.930 -> 1.970", "Ext_13", "Ext_14", "partial"),
         ("partial -> constant, 1.970", "Ext_14", "Ext_15", "constant")]
CSS_CRIT = 0.5


def settle_one(a):
    """CSS at the set values of sample s0 (88 periods), then 96 periods at those of s1: cycle-mean extract purity against the time
    since the change, and the time after which it stays within CSS_CRIT of its final value"""
    lab, s0, s1, to = a; d = params(); k = d["fIV2"] / 1.048; f2 = d["fII"]; n0, n1 = 88, 96
    row = lambda s: ("closed", SAMPLES[s][0] * f2, SAMPLES[s][2] * k, 2.335 - SAMPLES[s][0] * f2, SAMPLES[s][1], TP)
    out = O.sim(d, [row(s0)] * n0 + [row(s1)] * n1, None, PAPER_CF); t, pur = [], []
    for j in range(n0 - 4, n0 + n1 - 3):
        m = Mo.avg(out, j, 0, 4 * TP - .02); t.append((j + 4 - n0) * TP / 60); pur.append(100 * m[1] / (m[0] + m[1]))
    t, pur = np.array(t), np.array(pur); fin = pur[-1]; off = np.where(np.abs(pur - fin) > CSS_CRIT)[0]; i = off[-1] + 1 if len(off) else 0
    return dict(label=lab, s0=s0, s1=s1, to=to, t_h=t.tolist(), pur=pur.tolist(), start=float(pur[0]), css=float(fin),
                settle_h=float(t[i]), settle_periods=int(round(t[i] * 60 / TP)), drift_last_h=float(pur[-1] - pur[t >= t[-1] - 1][0]))


def outage():
    d = params(); res = {}
    for qf in (None, .276, .30):
        s = O.score(d, True, cf=PAPER_CF, qf47=qf)
        res["base" if qf is None else f"{qf:.3f}"] = dict(qf=.361 if qf is None else qf, J=float(s["J"]), M={n: [float(pu(v)), float(v[0] + v[1])] for n, v in s["M"].items()})
    b = res["base"]
    for k, r in res.items():
        if k == "base": continue
        r["dJ"] = r["J"] - b["J"]; r["dpur_max"] = max(abs(r["M"][n][0] - b["M"][n][0]) for n in b["M"])
        r["dtot_max_pct"] = max(abs(100 * (r["M"][n][1] / b["M"][n][1] - 1)) for n in b["M"])
    res["model"] = SETS["paper"]["src"]; res["index"] = 47; return res


def _samples(d, out):
    """model values of every HPLC sample of the objective from a simulated history (indices of data/plant/history.csv)"""
    return {**O.hplc2(out), **O.hplc3(out), **O.hplc5(d, out)}


def _pooled(out, i0, n):
    """time mean of the outlets over n whole periods from period i0 (constant outlet flows)"""
    T = np.array([out[j][0] for j in range(i0, i0 + n)]); A = np.array([Mo.avg(out, j, 0, out[j][0] - .01) for j in range(i0, i0 + n)])
    return (A * T[:, None]).sum(0) / T.sum()


def _stop(row, s, T_cut=None):
    """period with a stop of s seconds of the zone II, zone IV and feed pumps (S100 running, its flow goes to the extract), as period-mean
    flows; T_cut: the period ended T_cut min after the switch and the stop followed before the next switch (stop between two runs)"""
    lo, q2, q4, qe, qf, T = row; T = T if T_cut is None else T_cut + s / 60; f = 1 - s / (T * 60)
    return (lo, q2 * f, q4 * f, qe + q2 * (1 - f), qf * f, T)


def _build(hist, pre=(), at16=(), at83=(), mod=None):
    """history with periods put before period 0 and before the periods 16 and 83 of data/plant/history.csv and single periods replaced
    (mod); returns the rows and the position of every period of history.csv in them (the view of objective.score)"""
    rows, keep = list(pre), []
    for i, r in enumerate(hist):
        if i == 16: rows += list(at16)
        if i == 83: rows += list(at83)
        keep.append(len(rows)); rows.append((mod or {}).get(i, r))
    return rows, keep


def _record():
    """periods of the logged operation from the switch log (data/plant/switches.csv, plant clock)"""
    import csv, datetime as dt
    from common import DATA
    with open(os.path.join(DATA, "plant", "switches.csv"), newline="", encoding="utf-8") as f: R = list(csv.DictReader(f))
    t = lambda r: dt.datetime.fromisoformat(r["plant_time"])
    e3 = [t(r) for r in R if r["run"] == "Exp3 15 Dec"]; dts = [(b - a).total_seconds() for a, b in zip(e3, e3[1:])]
    t0 = dt.datetime(2026, 12, 15, 11, 6)                                            # start of SMB operation 11:06:57
    n1 = 1 + sum(1 for a, x in zip(e3, dts) if 600 < x < 720 and a > t0)              # phase 1: the first period + the logged 661-s steps
    n2 = sum(1 for x in dts if 850 < x < 950)                                        # phase 2: the 898-s periods (20:17:46-09:13:09)
    n6 = 1 + sum(1 for r in R if r["run"] == "Exp6 16 Dec" and t(r) < dt.datetime(2026, 12, 17, 10, 40, 30))   # 22:19:46 to the zone II change
    return dict(ph1=n1, ph1_kept=16, ph1_before0=31, ph1_after15=n1 - 31 - 16, night=n2, night_kept=20, ph6=n6, ph6_kept=45,
                ph5=3, ph5_h=41.78 / 60, warm=48, exp1_h=12.4, stops15_s=[78, 77], run_stops_min=[8.65, 2.77])


def history_sens():
    """how much the simplifications of the simulated plant history matter (paper model; nothing re-estimated). From the switch log
    (data/plant/switches.csv) and the lab record, history.csv leaves out 3 periods of phase 1 after Ext 3 (19:44:43-20:17:46), 32 of the
    52 periods of phase 2 (night, 20:17:46-09:13:09), phase 5 (3 periods, 21:35:13-22:17:00, with the run stops of 8.65 min before and
    2.8 min after it) and 29 of the 74 periods of phase 6 (22:19:46-10:40:57), and the two pump stops of 15 Dec (zone II, zone IV and feed
    off for 78 and 77 s, 17:42:14 and 18:31:31). Its column positions agree with the logged valve positions from period 16 on; in
    periods 0-15 (phase 1) they are one position behind, because 35 periods are left out before period 16.
    T1   warm start: 31, 48 or 96 periods of the paper model at the phase-1 set values from clean columns instead of 48 periods of the base
         model (31 = the periods from the start of SMB operation, 15 Dec 11:06:57, to period 0; 96 = cyclic steady state); exp1 = the
         12.4 h of feed at a fixed column position before it (14/15 Dec, valve not switching), then the 31 periods (the 1.8 h between
         them, valve restarts and 8 min of 30-s switching, not reconstructed)
    T2   phase 5 with its run stops and the 29 periods of phase 6 (32 periods before period 83)
    T3   the two pump stops of 15 Dec (periods 4 and 9)
    T4   phase 1 at the logged column positions (one period before period 0) and its 3 periods after Ext 3 (before period 16)
    T5   T4 and the 32 night periods: phase 2 complete; Ext 4 / Raf 2 also pooled over their vessel (20:15-09:15, the 52 night periods)
    all  T1 exp1, T2, T3 and T5 together: the logged operation from 14 Dec 20:51
    ext9 Ext 9 / Raf 5 over their collection window (09:20:35-10:00:38 laptop clock, periods 120-123) instead of periods 116-119 (the
         cycle of their RI record)
    The objective of every variant is evaluated on the periods of history.csv (objective.score view)."""
    d = params(); cf = PAPER_CF; base = O.score(d, True, cf=cf); hist = O.history(d); B = _samples(d, base["out"]); HP = O.DAT["HP"]
    EARLY = {"Ext_3", "Raf_1", "Ext4", "Raf2", "F021", "F012", "F013", "F014", "Ext5", "Z4mix", "Z4_F001", "Ext_6", "Ext_7", "Raf_4",
             "Z4_evening", "Ext_8_9", "Ext_8_13", "Ext_8_1", "Ext_8_5"}               # samples of phases 1-4 (periods 12-81)
    LR = set(B) - EARLY                                                            # samples of the long run (phase 6 on, periods >= 116)
    def cmp(S, J=None, skip=()):
        dp = {n: pu(S[n]) - pu(B[n]) for n in B if n not in skip}; dt = {n: 100 * (sum(S[n]) / sum(B[n]) - 1) for n in B if n not in skip}
        w = max(dp, key=lambda n: abs(dp[n])); v = max(dt, key=lambda n: abs(dt[n])); wl = max((n for n in dp if n in LR), key=lambda n: abs(dp[n]))
        r = dict(dpur_max=float(abs(dp[w])), dpur_max_at=w, dtot_max_pct=float(abs(dt[v])), dtot_max_at=v, dpur_max_longrun=float(abs(dp[wl])),
                 dpur_max_longrun_at=wl, dpur={n: float(x) for n, x in dp.items()}, dtot_pct={n: float(x) for n, x in dt.items()})
        if J is not None: r.update(J=float(J), dJ=float(J - base["J"]))
        return r
    two = lambda S, names, hp=None: {n: dict(base=[float(pu(B[n])), float(sum(B[n]))], var=[float(pu(S[n])), float(sum(S[n]))],
                                             **({} if hp is None else dict(hplc=[float(pu(hp[n])), float(sum(hp[n]))]))) for n in names}
    res = dict(base=dict(J=float(base["J"])), model=SETS["paper"]["src"], record=_record())
    p = Mo.physical(d, BASE, REAL); ecv = {n: d[n] for n in Mo.ECV}; st = {}
    starts = {f"T1_{n}": [hist[0]] * n for n in (31, 48, 96)}
    starts["T1_exp1"] = [(*hist[0][:5], 746.)] + [hist[0]] * 31                   # 12.4 h of feed at a fixed column position, then phase 1
    for k_, h_ in starts.items():
        _, ring = Mo.simulate(p, h_, cf, ecv, None); st[k_] = ring.get_state(); s = O.score(d, True, cf=cf, st0=st[k_])
        res[k_] = cmp(_samples(d, s["out"]), s["J"])
    # the parts of the logged operation that history.csv leaves out
    stops15 = {4: _stop(hist[4], 78.), 9: _stop(hist[9], 77.)}
    lo, q2, q4, qe, _, _ = hist[83]; k = .962; T5 = 41.78 / 3
    ph5 = [(lo, q2, q4, qe, np.array(q) * k, T5) for q in ([.41] * 4, [.385, .2, .2, .2], [.2] * 4)]   # 0.410 for 17 min, then 0.200
    ph5[-1] = _stop(ph5[-1], 166., T_cut=T5); run_stop = {82: _stop(hist[82], 8.65 * 60, T_cut=10.57)}
    pre1, ph1, night, ph6 = [hist[0]], [hist[15]] * 3, [hist[16]] * 32, [hist[83]] * 29
    V = dict(T2=(None, dict(at83=ph5 + ph6, mod=run_stop)), T3=(None, dict(mod=stops15)), T4=(None, dict(pre=pre1, at16=ph1)),
             T5=(None, dict(pre=pre1, at16=ph1 + night)),
             all=("T1_exp1", dict(pre=pre1, at16=ph1 + night, at83=ph5 + ph6, mod=stops15 | run_stop)))
    for k_, (w0, kw) in V.items():
        rows, keep = _build(hist, **kw); s = O.score(d, True, cf=cf, hist=rows, view=keep, st0=None if w0 is None else st[w0])
        S = _samples(d, s["out"]); res[k_] = dict(n_periods=len(rows), **cmp(S, s["J"]), **two(S, ("Ext_3", "Raf_1"), HP["j2"]))
        res[k_]["dJ_parts"] = {n: v - _parts(base)[n] for n, v in _parts(s).items()}
        if k_ in ("T5", "all"):
            i0 = keep[16] - 32; pool_ = _pooled(s["raw"], i0, 52); P = dict(Ext4=pool_[:2], Raf2=pool_[2:4])
            res[k_]["pooled"] = two(P, ("Ext4", "Raf2"), HP["j2"])
    e9 = Mo.avg(base["out"], 120, 0, 4 * O.TP - .02); S9 = dict(B, Ext_9=e9[:2], Raf_5=e9[2:4])
    res["ext9"] = dict(**cmp(S9), **two(S9, ("Ext_9",), HP["j3"]), **two(S9, ("Raf_5",), HP["j5"]))
    for k_, v in res.items():
        print(k_, v if not isinstance(v, dict) else {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ("dpur", "dtot_pct")})
    return res


def _parts(s):
    """terms of block A of the objective (15-16 Dec): RI (extract by period, raffinate by segment) and HPLC, as in objective.score"""
    ri = np.mean([(v / (.1 if i >= 48 else .2)) ** 2 for i, v in s["ex"].items()]) + .5 * np.mean([(v / 25) ** 2 for v in s["rf"].values()])
    return dict(ri=float(ri), hplc=float(np.mean([np.minimum(np.abs(x), 8) ** 2 for v in s["h2"].values() for x in v])))


SNAP = [0., 2.5, 5.0, 7.5, 9.9]          # min after the switch; 9.9 = just before the next switch (t* 10.015)
def profiles(d, prof, z2=1.970, nper=88):
    import station as St
    p = Mo.physical(d, BASE, REAL); ring = Mo.Ring(p, St.CF, ecv={n: d[n] for n in Mo.ECV})
    k4 = d["fIV2"] / 1.048; q2 = z2 * 1.868 / 1.85 * d["fII"]; qf = St.PROF[prof] * St.QF; snaps = {}
    take = lambda: np.stack([ring.cols[j].c.copy() for j in ring.order])          # zones I..IV
    def chunk(ring_, t_end):
        for s in SNAP:
            if s not in snaps and t_end / 60 >= s - 1e-9 and t_end / 60 < TP - 1e-6: snaps[s] = take()
    for n in range(nper):
        Q = dict(QI=St.QI, QII=q2, QIV=1.350 * k4, QF=float(qf.mean())); pf = None
        if np.ptp(qf) > 0: Q["parts"] = {k: np.ones(4) * Q[k] for k in ("QI", "QII", "QIV")} | {"QF": qf}; pf = Mo.PF
        if n < nper - 1: Mo.run_period(ring, Q, TP, pf); continue
        snaps[0.] = take(); Mo.run_period(ring, Q, TP, pf, cut_s=[s * 60 for s in SNAP if s > 0], on_chunk=chunk)
    return snaps


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "fig_data": fig_data()
    elif w == "css":
        R = pool(css_one, list(SAMPLES), nw=7); b = breakdown()
        for r in R: r["at_time"] = b["at_time"][r["name"]]
        wj("review_css", dict(css=R, **b))
    elif w == "settle": wj("review_settle", dict(rows=pool(settle_one, STEPS, nw=len(STEPS)), crit=CSS_CRIT))
    elif w == "outage": wj("outage_sens", outage())
    elif w == "history": wj("review_history", history_sens())
    elif w == "profiles":
        d = params(); res = {}
        for prof in ("constant", "pulsed"):
            for s, a in profiles(d, prof).items(): res[f"{prof}_{s:g}"] = a
        np.savez_compressed(os.path.join(RES, "profiles.npz"), **res, L=Mo.L_COL)   # bed length of the model (was 305 by mistake)
