"""Plant history, data and objective of the station model (paper Section 3.1; SI sections "Samples and their use in the parameter estimation"
and "Objective function at the estimate").

The objective J sums weighted squared residuals of
  A  extract and raffinate RI per period, 15-16 Dec (constant feed, loop opening, feed outage)            data/plant/ri_periods.csv set A
  B  extract and raffinate RI of the cycle of 16 Dec evening and of the first partial-feed cycle (17 Dec)    set B
  C  extract and raffinate RI of the sample cycles 17-18 Dec (Ext_10 ... Ext_15; Ext_13 and Ext_15 held out)  set C
  HPLC of the samples and fractions (data/hplc/samples.csv; term j2, j3, j5; "test" = held out)
  the 2025 runs Exp3 and Exp4 at cyclic steady state (HPAEC, data/earlier/runs_2025.csv)
  the raffinate RI of the step test before phase 1 (data/plant/step_exp1.csv)
  a weak prior on the flow factors, the RI response G and the column factors.
The RI of each period is compared after removing its own level (minimum or mean, the detector baselines drift) with the model's
extract total x G (fitted response) and the raffinate total x one gain per data set (least squares, clipped).
The plant history (data/plant/history.csv, 308 periods from the warm state) is simulated once per evaluation; the 2025 runs and the
step test are simulated from clean columns. Parameters d = factors on the base model (model.physical) plus the extra-column volumes,
the RI response G and the vial transport (Vt plug, Vm mixed volume, extract fractions only)."""
import os, csv
import numpy as np
import model as Mo
from common import DATA, BASE, REAL, PAPER_CF

TP, TE, T2 = 600.9 / 60, 642.05 / 60, 898 / 60          # t* [min]: partial feed 17-18 Dec, 16 Dec evening, 16 Dec
G2 = np.arange(.3, 14.6, .1); G5 = np.arange(.3, 9.75, .1)   # time grids [min after the switch] of the RI sets A/B and C
Q2_197 = 1.970 * 1.868 / 1.85                            # zone II at the set value 1.970 (flow meter)
QIs = 2.335                                              # zone I (eluent + recycle) on 17-18 Dec
# weak prior: name, start, sd (term 0.05 ((x - start) / sd)^2)
PRIOR = [("fII", .995, .005), ("fIV", .992, .008), ("fIV2", 1.048, .012), ("G", 5.1, .4), ("c0", .99, .02), ("c1", .99, .02), ("c2", .99, .02),
         ("c3", .99, .02), ("aG", 1., .15), ("aM", 1., .15), ("sG", 1., .3), ("sM", 1., .3), ("qsat", 1., .4)]
# porosity deviations e_i: the porosity of each column from its own 2025 pulse (pulses.py stage1, results/pulse_porosity.json:
# columns 1-4 0.296 / 0.372 / 0.403 / 0.433 at the weighed flows, mean EPS), sd 0.02 (twice the stage-1 standard error of
# 0.010-0.013: autocorrelated fraction residuals, one year between the pulses and the SMB experiments)
PRIOR += [("e0", .0267, .02), ("e1", -.0042, .02), ("e2", -.0797, .02), ("e3", .0572, .02)]
SEG = [("15 Dec", range(12, 16), True), ("night", range(32, 36), False), ("opening/open", range(36, 43), False), ("new point", range(48, 57), False)]
IE, IP = range(74, 78), range(116, 120)                  # set B: 16 Dec evening cycle, first partial-feed cycle
RIC5 = dict(Ext_10=148, Ext_11=168, Ext_12=192, Ext_13=256, Ext_14=280, Ext_15=304)    # set C: first period of each sample cycle
RI_FIT = ("Ext_10", "Ext_11", "Ext_12", "Ext_14"); RI_TEST = ("Ext_13", "Ext_15")
# samples taken while the feed was partial (left out by the validation estimate, objective(..., const=True))
PULSED = {"Raf_5", "Ext_10", "Raf_6", "Ext_12", "Raf_8", "Z4_A", "Z4_B", "Z4_C", "F026", "F027", "F028", "F029", "F030",
          "Ext_14", "Raf_10", "F031", "F032", "F033", "F034", "F035"}
pu = lambda q: 100 * q[1] / (q[0] + q[1])


def _csv(rel):
    with open(os.path.join(DATA, rel), newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def load():
    """all data of the objective"""
    D = dict(A={}, B={}, C={})
    for r in _csv(os.path.join("plant", "ri_periods.csv")):
        D[r["set"]].setdefault((int(r["period"]), r["sample"]), []).append((float(r["t_min"]), float(r["RI_E"]), float(r["RI_R"])))
    arr = lambda v: np.array([[x[1] for x in v], [x[2] for x in v]])
    for s, g in (("A", G2), ("B", G2), ("C", G5)):
        for v in D[s].values(): assert np.array_equal([x[0] for x in v], g)
    D2 = {i: arr(v) for (i, _), v in sorted(D["A"].items())}; D3 = {i: arr(v) for (i, _), v in sorted(D["B"].items())}
    D5 = {}
    for (i, n), v in sorted(D["C"].items()): D5.setdefault(n, []).append(arr(v))
    D5 = {n: D5[n] for n in RIC5}
    st = _csv(os.path.join("plant", "step_exp1.csv")); D5["Exp1"] = (np.array([float(r["t_h"]) for r in st]), np.array([float(r["RI_R"]) for r in st]))
    HPLC = {}
    for r in _csv(os.path.join("hplc", "samples.csv")): HPLC.setdefault(r["term"], {})[r["sample"]] = (float(r["Gal"]), float(r["Man"]))
    OLD = {r["run"]: (r["loop"], float(r["QI"]), float(r["QII"]), float(r["QIV"]), float(r["QF"]), float(r["tstar_min"]),
                      [float(r["CF_Gal"]), float(r["CF_Man"])], (float(r["HPAEC_purity"]), float(r["HPAEC_total"]))) for r in _csv(os.path.join("earlier", "runs_2025.csv"))}
    return dict(D2=D2, D3=D3, D5=D5, HP=HPLC, OLD=OLD, hist=_csv(os.path.join("plant", "history.csv")))


DAT = load()
CF_FIT = list(PAPER_CF)                                  # feed of the plant history (HPLC, 16-18 Dec); the paper model's fit feed


def history(d, qf47=None):
    """the 308 plant periods with the fitted flow factors: (loop, QII, QIV, QE, QF per quarter, t*); qf47 = feed of period 47"""
    k = d["fIV2"] / 1.048; out = []
    for r in DAT["hist"]:
        q2 = float(r["QII"]) * d["fII"]; q4 = float(r["QIV"]) * {"fIV": d["fIV"], "fIV2": d["fIV2"], "k": k}[r["QIV_factor"]]
        qe = float(r["QE"]) if r["QE"] else float(r["QI"]) - q2
        qf = np.array([float(r[f"QF_q{j}"]) for j in (1, 2, 3, 4)])
        if qf47 is not None and int(r["period"]) == 47: qf = np.ones(4) * qf47
        out.append((r["loop"], q2, q4, qe, qf, float(r["tstar_min"])))
    return out


def sim(d, hist, st0, cf, **kw):
    """simulate a history with the parameters d (factors on the base model)"""
    return Mo.simulate(Mo.physical(d, BASE, REAL, kw.pop("Vs", None)), hist, cf, {n: d[n] for n in Mo.ECV}, st0, **kw)[0]


_WARM = []
def warm():
    if not _WARM: _WARM.append(Mo.warm_state(BASE, REAL))
    return _WARM[0]


avg = Mo.avg


# ------------------------------------------------------------------------------------------------------- model sample values
def hplc2(out):
    """samples of 15-16 Dec (term j2) and the check Z4_F001"""
    return dict(Ext_3=avg(out, 12, 0, 4 * 661 / 60 - .01)[:2], Raf_1=avg(out, 12, 0, 4 * 661 / 60 - .01)[2:4], Ext4=avg(out, 32, 0, 4 * T2 - .01)[:2],
                Raf2=avg(out, 32, 0, 4 * T2 - .01)[2:4], F021=avg(out, 35, 10.08 - .8, 1.)[:2], Ext5=avg(out, 38, 3.3 - .5, 60.07)[:2],
                Z4mix=avg(out, 39, 0, 4 * T2 - .01)[4:6], Z4_F001=avg(out, 44, T2 - 3.2, 3.)[4:6])


def hplc3(out):
    """samples of 16 Dec evening and of the first partial-feed cycle (term j3)"""
    e = avg(out, 74, 0, 4 * TE - .01); p = avg(out, 116, 0, 4 * TP - .02); z = [avg(out, 116, a, TP / 2) for a in (0, TP / 2)]
    return dict(Ext_7=e[:2], Raf_4=e[2:4], Z4_evening=e[4:6], Ext_9=p[:2], Raf_5=p[2:4], Z4p=p[4:6], Z4_a=z[0][4:6], Z4_b=z[1][4:6])


def frac(out, i, a, b, Vt, Vm, Q):
    """extract vial filled from minute a to a+b of period i (clock at the vial), RI cell -> vial = plug Vt then mixed Vm, flow Q mL/min"""
    T0 = np.cumsum([0] + [o[0] for o in out]); lo = max(0, i - 3)
    t = np.concatenate([o[1] + T0[k] for k, o in enumerate(out[lo:i + 3], lo)]); y = np.concatenate([o[2][:, :2] for o in out[lo:i + 3]])
    dl, tm = Vt / Q, max(Vm / Q, 1e-3); u = np.arange(T0[i] + a - dl - 6 * tm - .5, T0[i] + a + b - dl, 1 / 120)
    c = np.c_[np.interp(u, t, y[:, 0]), np.interp(u, t, y[:, 1])]; f = np.exp(-(1 / 120) / tm); z = c[0].copy(); cm = np.empty_like(c)
    for n in range(len(u)): z = f * z + (1 - f) * c[n]; cm[n] = z
    m = u >= T0[i] + a - dl; return cm[m].mean(0)


def hplc5(d, out):
    """samples and fractions of 17-18 Dec (term j5 and the held-out tests)"""
    QE = QIs - 1.868 * d["fII"]; QE7 = QIs - Q2_197 * d["fII"]; Vt, Vm = d.get("Vt", .91), d.get("Vm", .2)
    four = lambda i: (avg(out, i, 0, 4 * TP - .02)[:2], avg(out, i, 0, 4 * TP - .02)[2:4])
    M = {}
    for n, i in (("Raf_5", 116), ("Ext_10", 148), ("Ext_11", 168), ("Ext_12", 192), ("Ext_13", 256), ("Ext_14", 280), ("Ext_15", 304)):
        e, r = four(i); M[n] = e if n.startswith("Ext") else r
        M[{"Ext_10": "Raf_6", "Ext_11": "Raf_7", "Ext_12": "Raf_8", "Ext_13": "Raf_9", "Ext_14": "Raf_10", "Ext_15": "Raf_11"}.get(n, n)] = r
    M |= dict(Z4_A=avg(out, 126, 0, TP / 2)[4:6], Z4_B=avg(out, 126, TP / 2, TP / 2)[4:6], Z4_C=avg(out, 152, 0, TP)[4:6], Ext_6=avg(out, 56, 0, 4 * 898 / 60 - .02)[:2])
    E = [0., 1.5, 3.5, 5.5, 7.5, TP]                                              # F026-F030: vials of period 125
    for k in range(5): M[f"F0{26 + k}"] = frac(out, 125, E[k], E[k + 1] - E[k], Vt, Vm, QE)
    E = [0., 2., 4., 6., 8., TP]                                                  # F031-F035: vials of period 261
    for k in range(5): M[f"F0{31 + k}"] = frac(out, 261, E[k], E[k + 1] - E[k], Vt, Vm, QE)
    for k in range(10): M[f"F0{36 + k}"] = frac(out, 284, k, 1., Vt, Vm, QE7); M[f"F0{46 + k}"] = frac(out, 302, k, 1., Vt, Vm, QE7)   # 1-min vials
    for k, n in enumerate(("F012", "F013", "F014")): M[n] = frac(out, 35, 1.08 + k, 1., Vt, Vm, 1.143)
    for k, n in enumerate(("Ext_8_9", "Ext_8_13", "Ext_8_1", "Ext_8_5")): M[n] = avg(out, 78 + k, 0, TE - .01)[:2]
    return M


# ------------------------------------------------------------------------------------------------------- objective
def score(d, full=False, cf=CF_FIT, leak=None, const=False, qf47=None, st0=None, hist=None, view=None):
    """objective at the parameters d. cf: feed of the plant history [g/L] (the Langmuir estimates used 5.98/8.80, the paper model
    5.98/9.03); leak: RI response of the extract detector k(B) (dict k0, k1, Bmin, Bmax, kpre) for the leak-corrected variant;
    const: only the constant-feed data (validation estimate, returns Jc); qf47: feed of period 47 (16 Dec feed outage);
    hist, view: another history (plant.py history) and the positions of the 308 periods of data/plant/history.csv in it
    (view None: hist has the same 308 periods); full=True also returns the whole simulated history (key raw)"""
    D, D3, D5, HP = DAT["D2"], DAT["D3"], DAT["D5"], DAT["HP"]
    raw = sim(d, history(d, qf47) if hist is None else hist, warm() if st0 is None else st0, list(cf), to=.9)
    out = raw if view is None else [raw[j] for j in view]
    # -- A: 15-16 Dec
    m = {i: np.array([np.interp(G2, out[i][1], out[i][2][:, 2 * c] + out[i][2][:, 2 * c + 1], right=np.nan) for c in (0, 1)]) for i in D if i < len(out)}
    e = {}; rr = []; num = den = 0
    for n, rg, free in SEG:
        rg = [i for i in rg if i in D]
        for i in rg: q = d["G"] * m[i][0] - D[i][0]; e[i] = q
        if free: o = np.nanmean([np.nanmean(e[i]) for i in rg]); e.update({i: e[i] - o for i in rg})
        a = np.concatenate([m[i][1] for i in rg]); b = np.concatenate([D[i][1] for i in rg]); k = np.isfinite(a) & np.isfinite(b)
        a, b = a[k] - a[k].mean(), b[k] - b[k].mean(); num += a @ b; den += a @ a; rr.append((n, a, b))
    gr = float(np.clip(num / den, 80, 125)); ex = {i: float(np.sqrt(np.nanmean(v ** 2))) for i, v in e.items()}
    rf = {n: float(np.sqrt(np.mean((gr * a - b) ** 2))) for n, a, b in rr}; H2 = hplc2(out)
    h2 = {n: [(H2[n][c] - v[c]) / (.05 * v[c] + .004) for c in (0, 1)] for n, v in HP["j2"].items()}
    J2 = np.mean([(v / (.1 if i >= 48 else .2)) ** 2 for i, v in ex.items()]) + .5 * np.mean([(v / 25) ** 2 for v in rf.values()]) + np.mean([np.minimum(np.abs(x), 8) ** 2 for v in h2.values() for x in v])
    prior = {n: .05 * ((d[n] - s0) / sd) ** 2 for n, s0, sd in PRIOR if n in d}
    J2 += .05 * sum(((d[n] - s0) / sd) ** 2 for n, s0, sd in PRIOR if n in d)
    # -- B: 16 Dec evening, first partial-feed cycle
    r3 = {}; a3 = []
    for i, y in D3.items():
        q = [np.interp(G2, out[i][1], out[i][2][:, 2 * c] + out[i][2][:, 2 * c + 1], right=np.nan) for c in (0, 1)]
        r3[i] = float(np.sqrt(np.nanmean((d["G"] * q[0] - y[0]) ** 2))); z = gr * q[1] - y[1]; a3.append(float(np.nanstd(z)))
    N3 = hplc3(out); h3 = {n: [(N3[n][c] - v[c]) / (.05 * v[c] + .01) for c in (0, 1)] for n, v in HP["j3"].items()}
    J3 = J2 + (2 * np.mean([(v / .8) ** 2 for v in r3.values()]) + .5 * np.mean([(v / 40) ** 2 for v in a3]) + 2 * np.mean([np.minimum(np.abs(x), 10) ** 2 for v in h3.values() for x in v]))
    # -- C: 17-18 Dec, 2025 runs, step test
    M = hplc5(d, out); h = {n: [(M[n][c] - v[c]) / (.05 * v[c] + .01) for c in (0, 1)] for n, v in HP["j5"].items()}
    z = lambda y: y - np.nanmin(y)
    mo = {n: [np.array([np.interp(G5, out[i][1], out[i][2][:, 2 * c] + out[i][2][:, 2 * c + 1]) for c in (0, 1)]) for i in range(i0, i0 + 4)] for n, i0 in RIC5.items()}
    er = {n: float(np.sqrt(np.mean([np.mean((d["G"] * z(m_[0]) - z(y[0])) ** 2) for m_, y in zip(mo[n], D5[n])]))) for n in RIC5}
    ra = {}
    for n in RIC5:
        a = np.concatenate([z(m_[1]) for m_ in mo[n]]); b = np.concatenate([z(y[1]) for y in D5[n]]); g_ = float(np.clip(a @ b / (a @ a), 80, 125)); ra[n] = float(np.std(g_ * a - b))
    o25 = {}
    for n, (lo, q1, q2, q4, qf, T, cf, (mp, mt)) in DAT["OLD"].items():
        oo = sim(d, [(lo, q2 * d["fII"], q4 * d["fIV"], q1 - q2 * d["fII"], np.ones(4) * qf, T)] * 44, None, cf); m_ = avg(oo, 40, 0, 4 * T - .02)
        o25[n] = (pu(m_), m_[0] + m_[1], mp, mt)
    t1 = sim(d, [("closed", 1.928 * d["fII"], 1.330 * d["fIV"], 2.284 - 1.928 * d["fII"], np.ones(4) * .362, 330.)], None, [5.98, 8.80])[0]
    tg, y1 = D5["Exp1"]; m1 = np.interp(tg - 15.5 / 60, t1[1] / 60, t1[2][:, 2] + t1[2][:, 3], left=0)     # feed line dead time 15.5 min
    g1 = float(np.clip(m1 @ y1 / (m1 @ m1), 60, 140)); r1 = float(np.sqrt(np.mean((g1 * m1 - y1) ** 2)))
    new = 2 * np.mean([np.minimum(np.abs(x), 10) ** 2 for v in h.values() for x in v]) + 2 * np.mean([(er[n] / .8) ** 2 for n in RI_FIT]) + .5 * np.mean([(ra[n] / 40) ** 2 for n in RI_FIT])
    new += np.mean([((a - mp) / 2.) ** 2 + ((b / mt - 1) / .15) ** 2 for a, b, mp, mt in o25.values()]) + .5 * (r1 / 25) ** 2
    J = J3 + new
    s = dict(J=J, J3=J3, J2=J2, new=new, M=M, h=h, er=er, ra=ra, o25=o25, exp1=(g1, r1), N3=N3, H2=H2, h2=h2, h3=h3, ex=ex, rf=rf, gr=gr,
             r3=r3, a3=a3, prior=prior, out=out, mo=mo, raw=raw)
    if leak is not None:                         # extract RI of set C against G k(B)/k_pre x model (leaking reference cell)
        lk = lambda B: (leak["k0"] + leak["k1"] * np.clip(B, leak["Bmin"], leak["Bmax"])) / leak["kpre"]
        er_l = {n: float(np.sqrt(np.mean([np.mean((d["G"] * lk(np.nanmin(y[0])) * z(m_[0]) - z(y[0])) ** 2) for m_, y in zip(mo[n], D5[n])]))) for n in RIC5}
        o_, n_ = 2 * np.mean([(er[n] / .8) ** 2 for n in RI_FIT]), 2 * np.mean([(er_l[n] / .8) ** 2 for n in RI_FIT])
        s.update(J=float(J - o_ + n_), er=er_l, er_G=er, ri_term=n_, ri_term_G=o_)
    if const:                                    # constant-feed part: every partial-feed sample, fraction and RI cycle removed
        h3c = {n: [(N3[n][c] - v[c]) / (.05 * v[c] + .01) for c in (0, 1)] for n, v in HP["j3"].items() if n in ("Ext_7", "Raf_4")}
        f3 = 2 * np.mean([(r3[i] / .8) ** 2 for i in IE]) + .5 * np.mean([(a3[j] / 40) ** 2 for j in range(len(IE))]) \
            + 2 * np.mean([np.minimum(np.abs(x), 10) ** 2 for v in h3c.values() for x in v])
        h5 = [x for n, v in h.items() if n not in PULSED for x in v]
        f5 = 2 * np.mean(np.minimum(np.abs(h5), 10) ** 2) + 2 * (er["Ext_11"] / .8) ** 2 + .5 * (ra["Ext_11"] / 40) ** 2
        f5 += np.mean([((a - mp) / 2.) ** 2 + ((b / mt - 1) / .15) ** 2 for a, b, mp, mt in o25.values()]) + .5 * (r1 / 25) ** 2
        s["Jc"] = float(J2 + f3 + f5)
    return s if full else float(s["Jc"] if const else s["J"])
