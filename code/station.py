"""Station model at cyclic steady state (paper Sections 6.3-6.6). Simulation only.
Steady state = 88 periods from clean columns, mean of the last cycle (4 periods); mean feed 0.198 mL/min, t* 10.015 min, Q_I 2.335 mL/min,
Q_IV as operated; the zone II flow is scanned (set values, real = set x 1.868 / 1.85). Feed modes: constant, partial (all feed in the
first half of the period, as operated), quarter (first quarter), late (second half).
  B       purity-recovery: station, constant / partial / quarter;  single: one column in batch, late cut
  C       four equal columns (mean porosity; v1.0.0 sets: mean volume);  C2  uneven dispersion (Bo per column from the 2025 pulses, same mean plate height)
  E       selectivity (mannose affinity x 1.05 / 1.10 / 1.25) and plates (Bo x 0.5 / 2 / 4)
  D       ideal units with 4 / 6 / 8 columns (no extra-column volume);  eqads: 6 and 8 columns with the adsorbent of 4
          (ideal units: NCYC_N cycles from clean columns; purity after NCYC_CHK cycles kept as the convergence check)
  V0      extra-column volumes removed step by step
  grid    spatial grid N_x 187 / 375 / 750 and a 4x finer time step;  phase: feed in the second half of the period
  batch   one column in batch: ideal / with its fittings / with the 2025 pulse path; the four columns in series, without and with
          their fittings (feed per adsorbent and time as in the SMB)
  reopt   3 x 3 grid of Q_I and Q_IV with a Q_E scan: station / no extra-column volume / mannose affinity x 1.05
  xpar    cost of the extra-column volume and the batch column for an alternative estimate (argument: parameter set)
  B, C, C2, E, D, single, V0 with a set argument: the same for that parameter set (-> results/paper_sims_<case>_<set>.json)
  xbatch  the four columns in series with their fittings in batch for the paper model and every alternative estimate of xpar
  scale   all flow rates x 0.8 and x 1.25 with t* divided by the same factor (same volumes per period): purity and recovery unchanged?
  km      local equilibrium: rate constant of the linear driving force x 10 and x 100 (the kernel reaches q = q* through a fast LDF)
python station.py <case> [set]   -> results/paper_sims_<case>.json | results/review_<case>.json"""
import os, sys, copy, time
from functools import partial
import numpy as np
import model as Mo
from common import BASE, REAL, params, rj, wj, pool, at_rec, curves

TP, QF, QI, NPER = 600.9 / 60, .198, 2.335, 88
CF = [5.98, 9.03]                                                 # feed of the station simulations [g/L] (measured)
PROF = dict(constant=np.ones(4), pulsed=np.array([2., 2., 0., 0.]), quarter=np.array([4., 0., 0., 0.]), late=np.array([0., 0., 2., 2.]))
Z2 = np.round(np.arange(1.78, 2.061, .02), 3)                     # zone II set values
Z2N = np.round(np.arange(1.50, 1.861, .03), 3)                    # zone II real flow in the ideal units (no extra-column volume)
CFG = {"4 (1-1-1-1)": (1, 1, 1, 1), "6 (1-2-2-1)": (1, 2, 2, 1), "8 (2-2-2-2)": (2, 2, 2, 2)}
NCYC_N, NCYC_CHK = 60, 45                                         # cycles to cyclic steady state of the ideal units of D / eqads; check
COL_OF = (0, 2, 3, 1)                                             # model column j holds physical column COL_OF[j] + 1


def bo_colf():
    """Bo factor per model column from the pulse check (fit B), harmonic mean 1 (same mean plate height)"""
    b = np.array(rj("pulse_check")["fits"]["B"]["bo_factor"]); return b[list(COL_OF)] / (4 / np.sum(1 / b))


def steady(a, d=None, cf=CF, nx=Mo.NX, vardt=Mo.VARDT):
    """a = (zone II set, feed mode, overrides {d: parameter changes, Vs: column volumes, bo_col: Bo factor per model column,
    s: all flow rates x s and t* / s, nx: grid nodes per column})"""
    z2, prof, ov = a; nx = int(ov.get("nx", nx)); d = dict(params() if d is None else d, **ov.get("d", {})); k = d["fIV2"] / 1.048; q2 = z2 * 1.868 / 1.85 * d["fII"]
    p = Mo.physical(d, BASE, ov.get("Vs") or REAL, eps=ov.get("eps")); s = float(ov.get("s", 1.0))
    if "km" in ov: p["kmG"] = p["kmM"] = float(ov["km"])     # rate constant of the LDF (check of local equilibrium)
    out = Mo.simulate(p, [("closed", q2 * s, 1.350 * k * s, (QI - q2) * s, PROF[prof] * QF * s, TP / s)] * NPER, cf, {n: d[n] for n in Mo.ECV},
                      None, vardt, nx=nx, bo_fac=ov.get("bo_col"))[0]
    m = Mo.avg(out, NPER - 4, 0, 4 * TP / s - .02); QE = QI - q2
    return dict(z2=z2, prof=prof, pur=100 * m[1] / (m[0] + m[1]), tot=m[0] + m[1], rec=100 * m[1] * QE / (QF * cf[1]), raf_pur_gal=100 * m[2] / (m[2] + m[3]))


def mean_column(d):
    """one column of the mean fitted volume (model column 0), isotherm and Bo of the estimate"""
    if "e0" in d: p = dict(BASE, Vs=[1.0] * 4, L=Mo.L_COL, epsk=[Mo.EPS] * 4)                   # porosity per column: mean column = EPS
    else: p = dict(BASE, Vs=[np.mean([v * d[f"c{i}"] for i, v in enumerate(REAL)])] * 4, L=Mo.L_COL_V1)
    p["BoG"] *= d["BoG"]; p["BoM"] *= d["BoM"]
    for k in ("aG", "aM", "sG", "sM", "qsat"): p[k] *= d[k]
    if d.get("Bo_qref") is not None: p["Bo_qref"] = float(d["Bo_qref"])
    return Mo.columns(p)[0]


def single_column(d, Q=1.25, cut_n=60, cf=CF):
    """one column (mean volume) in batch, elution with water, late cut; injection volume so that the feed per column and time
    equals the SMB (0.198 / 4 mL/min)"""
    col0 = mean_column(d); vinj = 1.0
    for _ in range(4):
        col = copy.deepcopy(col0); col.init(Q, 1.0, Mo.NX); n_inj = int(round(vinj / Q * 60)); y = []; top = -np.inf
        for n in range(int(120 * 60)):
            cin = np.array(cf) if n < n_inj else np.zeros(2); y.append(col.step(cin, cin)); top = max(top, y[-1].sum())
            if n > n_inj + 600 and y[-1].sum() < 1e-4 * top: break
        y = np.array(y); t_cyc = len(y) / 60; v_new = QF / 4 * t_cyc
        if abs(v_new - vinj) < .02: break
        vinj = v_new
    cs = np.cumsum(y[::-1], 0)[::-1]; tot = y.sum(0); res = []
    for i in np.linspace(0, len(y) - 1, cut_n).astype(int):
        g, mn = cs[i]; res.append(dict(t_cut=i / 60, pur=100 * mn / (g + mn), rec=100 * mn / tot[1]))
    return dict(vinj=vinj, t_cycle=len(y) / 60, Q=Q, curve=res)


# ------------------------------------------------------------------------------------------------ ideal unit (no extra-column volume)
def ideal(col0, cfg, Q, tstar, prof, cf, ncyc=30, dt=1.0, tol=0.0, nx=Mo.NX, ckpt=()):
    """N-column SMB of copies of col0; cfg = columns per zone; closed loop; feed between zones II and III with the feed profile
    (4 equal parts); node coupling uses the previous step's outlet only at the zone IV -> zone I node. Mean of the last cycle.
    Cyclic steady state: ncyc cycles from clean columns (tol > 0: stop earlier once a cycle changes the extract by less than tol).
    nx: grid nodes per column; ckpt: cycle counts at which purity and recovery are also recorded (convergence check)"""
    N = sum(cfg); zone = np.repeat(np.arange(4), cfg)
    cols = [copy.deepcopy(col0) for _ in range(N)]
    for c in cols: c.c = None; c.qs = None
    nsteps = int(round(tstar * 60 / dt)); part = np.minimum((np.arange(nsteps) * 4) // nsteps, 3)
    QF_t = Q["QF"] * np.asarray(prof, float)[part]
    flows = lambda qf: np.array([Q["QI"], Q["QII"], Q["QII"] + qf, Q["QIV"]])
    cin_old = [np.zeros(2) for _ in range(N)]; outIV = np.zeros(2); hist = []; last = None; at = {}; QE = Q["QI"] - Q["QII"]
    for per in range(ncyc * N):
        pos_col = [(i + per) % N for i in range(N)]; cur_q = None; ext = np.zeros(2); raf = np.zeros(2); vext = vraf = 0.
        for n in range(nsteps):
            Qz = flows(QF_t[n])
            if cur_q is None or Qz[2] != cur_q[2]:
                for i in range(N): cols[pos_col[i]].init(Qz[zone[i]], dt, nx)
                cur_q = Qz
            c = Q["QIV"] * outIV / Q["QI"]                                    # zone I inlet: zone IV outlet + water
            for i in range(N):
                if i > 0 and zone[i] != zone[i - 1] and zone[i] == 2:        # feed node before zone III
                    c = (Q["QII"] * c + QF_t[n] * np.asarray(cf)) / Qz[2]
                col = cols[pos_col[i]]; o = col.step(c, cin_old[i]); cin_old[i] = c; c = o
                if i == N - 1 or zone[i + 1] != zone[i]:
                    if zone[i] == 0: ext += o * (Qz[0] - Qz[1]) * dt; vext += (Qz[0] - Qz[1]) * dt
                    if zone[i] == 2: raf += o * (Qz[2] - Qz[3]) * dt; vraf += (Qz[2] - Qz[3]) * dt
            outIV = c
        hist.append((ext / vext, raf / vraf))
        if (per + 1) % N == 0:
            e = np.mean([h[0] for h in hist[-N:]], 0)
            if (per + 1) // N in ckpt: at[str((per + 1) // N)] = dict(pur=float(100 * e[1] / e.sum()), rec=float(100 * e[1] * QE / (Q["QF"] * cf[1])))
            if last is not None and np.abs(e - last).max() < tol * max(e.sum(), 1e-6) and per + 1 >= 4 * N: break
            last = e
    e = np.mean([h[0] for h in hist[-N:]], 0); r = np.mean([h[1] for h in hist[-N:]], 0)
    return dict(pur=100 * e[1] / e.sum(), tot=float(e.sum()), rec=100 * e[1] * QE / (Q["QF"] * cf[1]), raf=r.tolist(), periods=len(hist), at=at)


def steady_n(a, d=None, f=1.0):
    """ideal unit, same flows and t* for every N (f: column length and Bo x f, t* x f = same adsorbent for 6 / 8 columns)"""
    q2, prof, cfg = a; d = params() if d is None else d; col = copy.deepcopy(mean_column(d)); col.L = col.L * f; col.Bo = col.Bo * f
    k = d["fIV2"] / 1.048
    r = ideal(col, CFG[cfg], dict(QI=QI, QII=q2, QIV=1.350 * k, QF=QF), TP * f, PROF[prof], CF, ncyc=NCYC_N, ckpt=(NCYC_CHK,))
    c = r["at"][str(NCYC_CHK)]
    return dict(z2=q2, prof=prof, tag=cfg, pur=float(r["pur"]), tot=r["tot"], rec=float(r["rec"]), periods=r["periods"], pur_chk=c["pur"], rec_chk=c["rec"])


def conv(R, keys=("tag", "prof")):
    """convergence of the ideal units: purity at 5 / 10 / 20 % recovery after NCYC_N minus that after NCYC_CHK cycles"""
    a, b = curves(R, keys), curves([dict(r, pur=r["pur_chk"], rec=r["rec_chk"]) for r in R], keys)
    return {k: {R0: a[k][R0] - b[k][R0] for R0 in a[k]} for k in a}


# ------------------------------------------------------------------------------------------------ batch, re-optimisation
def tanks(cin, V, n, Q, dt=1.0):
    """n CSTRs in series of total volume V [mL] at Q [mL/min], implicit Euler"""
    if V <= 1e-6: return cin
    a = Q / 60 * dt / (V / n); y = np.zeros((n, 2)); out = np.empty_like(cin)
    for t in range(len(cin)):
        x = cin[t]
        for j in range(n): y[j] = (y[j] + a * x) / (1 + a); x = y[j]
        out[t] = x
    return out


class _Tanks:
    """n CSTRs in series of total volume V [mL] at Q [mL/min], implicit Euler, one time step dt [s] at a time"""
    def __init__(self, V, n, Q, dt=1.0):
        self.a = Q / 60 * dt / (V / n) if V > 1e-6 else None; self.y = np.zeros((n, 2))
    def step(self, x):
        if self.a is None: return np.asarray(x, float)
        for j in range(len(self.y)): self.y[j] = (self.y[j] + self.a * x) / (1 + self.a); x = self.y[j]
        return x.copy()


def batch_one(a, d=None):
    """batch chromatography with a late cut, one injection eluted completely before the next, feed per adsorbent and time as in the SMB:
    one column of the mean volume: ideal / fittings (V_in before, V_out after, 3 tanks each) / path2025;
    series4: the four columns of the unit (fitted volumes) in series, no fittings / series4_fittings: each with its V_in and V_out"""
    var, Q = a; d = params() if d is None else d; vinj = 1.0; cf = np.array(CF); ser = var.startswith("series")
    col0 = mean_column(d) if not ser else None
    if ser:                                                         # the four fitted columns (volumes c_k x 2025 pulses), isotherm and Bo of the estimate
        p = Mo.physical(d, BASE, REAL); cols0 = Mo.columns(p)
    for _ in range(6):
        n_inj = int(round(vinj / Q * 60))
        if not ser:
            col = copy.deepcopy(col0); col.init(Q, 1.0, Mo.NX); N = int(180 * 60)
            cin = np.zeros((N, 2)); cin[:n_inj] = cf
            if var == "fittings": cin = tanks(cin, d["VDN"], 3, Q)
            y = np.array([col.step(cin[n], cin[n]) for n in range(N)])
            if var == "fittings": y = tanks(y, d["VDO"], 3, Q)
        else:
            cols = [copy.deepcopy(c) for c in cols0]; [c.init(Q, 1.0, Mo.NX) for c in cols]; N = int(4 * 180 * 60); fit = var.endswith("fittings")
            ti = [_Tanks(d["VDN"] if fit else 0., 3, Q) for _ in cols]; to = [_Tanks(d["VDO"] if fit else 0., 3, Q) for _ in cols]
            prev = [np.zeros(2) for _ in cols]; y = np.empty((N, 2)); top = 0.
            for n in range(N):
                c = cf if n < n_inj else np.zeros(2)
                for j, col in enumerate(cols):
                    c = ti[j].step(c); o = col.step(c, prev[j]); prev[j] = c; c = to[j].step(o)
                y[n] = c; top = max(top, c.sum())
                if n > n_inj + 600 and c.sum() < 1e-5 * top: y = y[:n + 1]; break
        if var == "path2025":                                       # pulse path of the pulse check, fit A
            import pulses
            t = np.arange(1, N + 1) / 60.; y = pulses.path(t, y, Q, *rj("pulse_check")["fits"]["A"]["x"][:3])
        tot = y.sum(1); last = np.nonzero(tot > 1e-4 * tot.max())[0][-1]; y = y[:last + 1]
        t_cyc = len(y) / 60; v_new = QF / 4 * (4 if ser else 1) * t_cyc
        if abs(v_new - vinj) < .02: break
        vinj = v_new
    cs = np.cumsum(y[::-1], 0)[::-1]; tot = y.sum(0); res = []
    for i in np.linspace(0, len(y) - 1, 120).astype(int):
        g, mn = cs[i]; vol = (len(y) - i) / 60 * Q
        res.append(dict(t_cut=i / 60, pur=100 * mn / (g + mn), rec=100 * mn / tot[1], conc=float((g + mn) / 60 * Q / max(vol, 1e-9))))
    return dict(var=var, Q=Q, vinj=vinj, t_cycle=t_cyc, eluent_per_feed=Q * t_cyc / vinj, curve=res)


NO_ECV = {"fV2": 1e-3, "fV4": 1e-3, "VDO": 0., "VDN": 0., "VE": 0., "V23": 0., "VR": 0., "V1": 0., "V0": 0.}
def reopt_one(a, d=None):
    tag, qi, f4, qe, prof = a; d = params() if d is None else d
    d = dict(d, **{"station": {}, "no extra-column volume": NO_ECV, "mannose affinity x1.05": {"aM": d["aM"] * 1.05}}[tag]); q2 = qi - qe
    p = Mo.physical(d, BASE, REAL); k = d["fIV2"] / 1.048
    out = Mo.simulate(p, [("closed", q2, 1.350 * k * f4, qe, PROF[prof] * QF, TP)] * NPER, CF, {n: d[n] for n in Mo.ECV})[0]
    m = Mo.avg(out, NPER - 4, 0, 4 * TP - .02)
    return dict(tag=tag, QI=qi, f4=f4, QE=qe, prof=prof, pur=100 * m[1] / (m[0] + m[1]), tot=float(m[0] + m[1]), rec=100 * m[1] * qe / (QF * CF[1]))


# ------------------------------------------------------------------------------------------------ cases
def paper_case(name, xset=None):
    d = params() if xset is None else params(xset, xpar=True)
    if name == "single": return single_column(d)
    if name == "D":
        R = pool(partial(steady_n, d=d), [(q, pr, cfg) for cfg in CFG for pr in ("constant", "pulsed") for q in Z2N]); return dict(params=d, rows=R, conv=conv(R), ncyc=NCYC_N, nchk=NCYC_CHK)
    if "e0" in d: eq_ = {"eps": [Mo.EPS] * 4}                                                  # four equal columns: mean porosity
    else: eq_ = {"Vs": [float(np.mean([v * d[f"c{i}"] for i, v in enumerate(REAL)]) / d[f"c{i}"]) for i in range(4)]}   # equal effective volumes
    if name == "B": L = [(z, pr, {}) for pr in ("constant", "pulsed", "quarter") for z in Z2]
    if name == "C": L = [(z, pr, dict(eq_)) for pr in ("constant", "pulsed") for z in Z2]
    if name == "C2": L = [(z, pr, {"bo_col": bo_colf().tolist(), "tag": "uneven Bo"}) for pr in ("constant", "pulsed") for z in Z2]
    if name == "E":
        L = []
        for s in (1.0, 1.05, 1.10, 1.25):                       # mannose affinity x s
            zz = np.round(np.arange(1.78, 2.161, .02), 3) if s == 1.10 else Z2      # x1.10, constant feed: recovery reaches 10 % only above 2.06
            L += [(z, pr, {"d": {"aM": d["aM"] * s}, "tag": f"sel x{s}"}) for pr in ("constant", "pulsed") for z in zz]
        hi = {"nx": 750} if xset else {}                        # other sets: Bo x2 / x4 on N_x 750 (paper model: case grid, plant.py fig_data)
        for f in (.5, 2., 4.):                                  # plates x f (both Bo)
            L += [(z, pr, {"d": {"BoG": d["BoG"] * f, "BoM": d["BoM"] * f}, "tag": f"Bo x{f}", **(hi if f > 1 else {})}) for pr in ("constant", "pulsed") for z in Z2]
        if xset: L += [(z, pr, {"tag": "station nx750", **hi}) for pr in ("constant", "pulsed") for z in Z2]
    if name == "V0":
        V = {"station": {}, "no V2/V4": {"fV2": 1e-3, "fV4": 1e-3}, "no V2/V4/VD": {"fV2": 1e-3, "fV4": 1e-3, "VDO": 0., "VDN": 0.}, "none": NO_ECV}
        Zr = [round(x, 3) for x in np.arange(1.50, 2.06 + 1e-9, .04)]
        L = [(t, z, p_) for t in V for p_ in ("constant", "pulsed") for z in Zr]
        R = pool(partial(steady, d=d), [(z, p_, {"d": V[t]}) for t, z, p_ in L])
        return [dict(r, tag=t, z2=z, prof=p_) for r, (t, z, p_) in zip(R, L)]
    R = pool(partial(steady, d=d), L)
    for r, (z, pr, ov) in zip(R, L): r["tag"] = ov.get("tag", "uneven" if name != "C" else "equal")
    return dict(params=d, rows=R)


def review_case(name, xset=None):
    d = params()
    if name == "grid":
        res = []
        ov = {"station": {}, "Bo x2": {"d": {"BoG": d["BoG"] * 2, "BoM": d["BoM"] * 2}}, "Bo x4": {"d": {"BoG": d["BoG"] * 4, "BoM": d["BoM"] * 4}},
              "uneven Bo": {"bo_col": bo_colf().tolist()}}
        for nx, vdt, tags in ((187, None, tuple(ov)), (375, None, tuple(ov)), (750, None, tuple(ov)), (750, (0.25, 2.0, 1.1), ("station", "Bo x4"))):
            L = [(z, pr, dict(ov[t], tag=t)) for t in tags for pr in ("constant", "pulsed") for z in Z2]
            R = pool(partial(steady, nx=nx, vardt=vdt or Mo.VARDT), L)
            for r, (z, pr, o) in zip(R, L): r.update(nx=nx, tag=o["tag"], vdt="fine" if vdt else "default")
            res += R
        summ = {}
        for r in res: summ.setdefault((r["tag"], r["prof"], r["nx"], r["vdt"]), []).append(r)
        return dict(rows=res, at_rec={" | ".join(map(str, k)): {f"{R0}": at_rec(v, R0) for R0 in (5, 10, 20)} for k, v in summ.items()})
    if name == "phase":
        L = [(z, pr, {"tag": "station"}) for pr in ("constant", "pulsed", "quarter", "late") for z in Z2]; R = pool(partial(steady, cf=CF), L)
        for r in R: r.update(nx=Mo.NX, tag="station")
        return dict(rows=R, at_rec=curves(R))
    if name == "batch":
        R = pool(batch_one, [(v, 1.25) for v in ("ideal", "fittings", "path2025", "series4", "series4_fittings")] + [("series4_fittings", QI)], nw=6)
        for r in R:
            r["at_rec"] = {f"{R0}": at_rec(r["curve"], R0) for R0 in (5, 10, 20)}
            cc = sorted(r["curve"], key=lambda c: c["rec"]); r["conc_at_10"] = float(np.interp(10, [c["rec"] for c in cc], [c["conc"] for c in cc]))
        B = rj("paper_sims_B")["rows"]; k = d["fIV2"] / 1.048; QD = QI - 1.350 * k; smb = {}
        for pr in ("constant", "pulsed"):
            rr = sorted([r for r in B if r["prof"] == pr], key=lambda r: r["rec"])
            smb[pr] = dict(pur10=at_rec(rr, 10), tot10=float(np.interp(10, [r["rec"] for r in rr], [r["tot"] for r in rr])), eluent_per_feed=QD / QF)
        meas = []                                               # measured 2025 late cuts (pulse check, fit A)
        for rw in rj("pulse_check")["fits"]["A"]["rows"]:
            cm = sorted(rw["cut_meas"], key=lambda c: c["rec"]); cp = sorted(rw["cut_path"], key=lambda c: c["rec"])
            whole = [c for c in rw["cut_meas"] if c["rec"] > 99.9][0]["pur"]; wp = [c for c in rw["cut_path"] if c["rec"] > 99.9][0]["pur"]
            meas.append(dict(column=rw["column"], whole=whole, at10=float(np.interp(10, [c["rec"] for c in cm], [c["pur"] for c in cm])),
                             model_path_whole=wp, model_path_at10=float(np.interp(10, [c["rec"] for c in cp], [c["pur"] for c in cp]))))
        return dict(batch=R, smb=smb, pulses_2025=meas)
    if name == "eqads":
        L = [(q, pr, cfg, f) for cfg, f in (("4 (1-1-1-1)", 1.0), ("6 (1-2-2-1)", 4 / 6), ("8 (2-2-2-2)", 0.5)) for pr in ("constant", "pulsed") for q in Z2N]
        R = pool(eqads_one, L)
        return dict(rows=R, at_rec=curves(R), conv=conv(R), ncyc=NCYC_N, nchk=NCYC_CHK)
    if name == "reopt":
        QE = np.round(np.arange(0.20, 0.601, 0.04), 3); T = ("station", "no extra-column volume", "mannose affinity x1.05")
        R = pool(reopt_one, [(t, qi, f4, qe, pr) for t in T for qi in (2.135, 2.335, 2.535) for f4 in (0.93, 1.0, 1.07) for pr in ("constant", "pulsed") for qe in QE])
        best = {}
        for t in T:
            for pr in ("constant", "pulsed"):
                g = {}
                for r in R:
                    if r["tag"] == t and r["prof"] == pr: g.setdefault((r["QI"], r["f4"]), []).append(r)
                v = {f"{qi}/{f4}": at_rec(rows, 10) for (qi, f4), rows in g.items()}
                ok = {kk: x for kk, x in v.items() if np.isfinite(x)}; b = max(ok, key=ok.get) if ok else None
                best[f"{t} | {pr}"] = dict(station_point=v.get("2.335/1.0"), best=b, best_pur=ok.get(b) if b else None, grid=v)
        return dict(rows=R, best=best)
    if name == "scale":                                         # all flow rates x s, t* / s: same volumes per period
        S_ = (1.0, 0.8, 1.25); L = [(z, pr, {"s": s_}) for s_ in S_ for pr in ("constant", "pulsed") for z in Z2]; R = pool(steady, L)
        for r, (z, pr, o) in zip(R, L): r["s"] = o["s"]
        base = {(r["z2"], r["prof"]): r for r in R if r["s"] == 1.0}
        dev = [dict(s=r["s"], z2=r["z2"], prof=r["prof"], dpur=r["pur"] - base[(r["z2"], r["prof"])]["pur"],
                    drec=r["rec"] - base[(r["z2"], r["prof"])]["rec"]) for r in R if r["s"] != 1.0]
        at10 = {f"{s_} | {pr}": at_rec([r for r in R if r["s"] == s_ and r["prof"] == pr], 10) for s_ in S_ for pr in ("constant", "pulsed")}
        return dict(rows=R, dev=dev, dpur_max=max(abs(x["dpur"]) for x in dev), drec_max=max(abs(x["drec"]) for x in dev), s=S_, at10=at10)
    if name == "km":                                            # local equilibrium: LDF rate constant x 10 and x 100
        K_ = (1e3, 1e4, 1e5); L = [(z, pr, {"km": k_}) for k_ in K_ for pr in ("constant", "pulsed") for z in Z2]; R = pool(steady, L)
        for r, (z, pr, o) in zip(R, L): r["km"] = o["km"]
        at = {f"{k_:g} | {pr} | {R0}": at_rec([r for r in R if r["km"] == k_ and r["prof"] == pr], R0)
              for k_ in K_ for pr in ("constant", "pulsed") for R0 in (5, 10, 20)}
        dmax = max(abs(at[f"{k_:g} | {pr} | {R0}"] - at[f"1000 | {pr} | {R0}"]) for k_ in K_[1:] for pr in ("constant", "pulsed") for R0 in (5, 10, 20))
        return dict(rows=R, km=K_, at=at, dpur_max=dmax)
    if name == "xbatch":                                        # four columns in series with their fittings for every parameter set of xpar
        R = pool(_xb, [(s, q) for s in XB_SETS for q in (1.25, QI)], nw=6); return dict(rows=R)
    if name == "xpar":                                          # alternative estimate: station and no-ECV purity at 10 % recovery, batch column
        dx = params(xset, xpar=True); QE = np.round(np.arange(0.20, 0.601, 0.04), 3); T = ("station", "no extra-column volume")
        L = [(t, qi, 1.0, qe, pr) for t in T for qi in (2.135, 2.335) for pr in ("constant", "pulsed") for qe in QE]
        R = pool(partial(reopt_one, d=dx), L)
        at = {f"{t} | {pr} | {qi}": at_rec([r for r in R if r["tag"] == t and r["prof"] == pr and r["QI"] == qi], 10)
              for t in T for pr in ("constant", "pulsed") for qi in (2.135, 2.335)}
        B = pool(partial(batch_one, d=dx), [(v, 1.25) for v in ("ideal", "fittings")], nw=2)
        for r in B: r["at_rec"] = {f"{R0}": at_rec(r["curve"], R0) for R0 in (5, 10, 20)}
        return dict(xpar=xset, d=dx, rows=R, at10=at, batch=[{k: v for k, v in r.items() if k != "curve"} for r in B])
    raise ValueError(name)


XB_SETS = ("paper", "langmuir", "langmuir_const", "validation", "vatt_0p5", "vatt_2p0", "free")
def _xb(a):
    """four columns in series with their fittings for a parameter set (as used by xpar), at the flow rate Q"""
    s, q = a; d = params() if s == "paper" else params(s, xpar=True); r = batch_one(("series4_fittings", q), d)
    return dict(set=s, Q=q, vinj=r["vinj"], t_cycle=r["t_cycle"], eluent_per_feed=r["eluent_per_feed"],
                at_rec={f"{R0}": at_rec(r["curve"], R0) for R0 in (5, 10, 20)})


def eqads_one(a):
    q, pr, cfg, f = a; r = steady_n((q, pr, cfg), f=f); r.update(tag=f"{cfg} equal adsorbent", f=f); return r


if __name__ == "__main__":
    w = sys.argv[1]; t0 = time.time()
    if w in ("B", "C", "C2", "E", "D", "single", "V0"): wj(f"paper_sims_{w}" + (f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""), paper_case(w, *sys.argv[2:3]))
    else:
        res = review_case(w, *sys.argv[2:3]); res["elapsed_min"] = (time.time() - t0) / 60
        wj(f"review_{w}" + (f"_{sys.argv[2]}" if w == "xpar" else ""), res)
    print(f"{w} {' '.join(sys.argv[2:])}: {(time.time() - t0) / 60:.1f} min", flush=True)
