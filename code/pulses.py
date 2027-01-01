"""The 2025 single-column pulses (paper Section 3.2; SI section "Single-column pulses"): stage 1, the porosity of each column
from its own pulse (the prior of the estimate), and the check of the station model against the pulses,
and the physical constants of an estimate (parameter tables of the paper and the SI).
For each pulse (P3 column 1, P2 column 2, P5 column 3, P4 column 4) the fitted model column of that physical column is run alone
at the weighed flow of the pulse (pulse_conditions_2025.csv) with the pulse feed (6.70 / 9.06 g/L; injected amount from the mass
balance of the HPAEC fractions). The path outside the column (plug Vp + gamma-dispersed volume Vm in n tanks) is fitted on the
fractions of all four pulses: fit A with the columns as estimated, fit B with a Bo factor per column as well (used for the
uneven-dispersion case C2 of station.py).
Stage 1 (porosity prior of the estimate): the porosity of each column from its own pulse, with the isotherm and Bo of the estimate,
the mean porosity fixed at EPS and the same path fitted on all four pulses (objective.PRIOR e0..e3); P1 predicted with it. Checks: the
set instead of the weighed flow rates; a common clock offset of the noted sample times fitted on all five pulses.
Pulse P1 (column 3 at 2.5 mL/min, twice the flow rate of P5 on the same column; 1-min fractions, the first one not analysed) is not in
the path fits: it is predicted with the columns and the path of fit A, as a test of the flow dependence of retention and band broadening.
python pulses.py stage1  -> results/pulse_porosity.json
python pulses.py check   -> results/pulse_check.json
python pulses.py phys    -> results/phys_<set>.json for every parameter set"""
import os, sys, csv, copy
import numpy as np
import model as Mo
from common import BASE, REAL, DATA, SETS, params, wj

CF_P = np.array([6.698647269445965, 9.056591277366559])      # pulse feed [g/L] (HPAEC of the 2025 pulse feed)
SEL = [(1, "P3"), (2, "P2"), (3, "P5"), (4, "P4")]           # physical column, pulse (path fits)
SEL_TEST = [(3, "P1")]                                        # predicted with the path of fit A
COL_OF = (0, 2, 3, 1)                                         # model column j holds physical column COL_OF[j] + 1


def column(d, col):
    """model column of physical column col (1..4), clean"""
    return Mo.columns(Mo.physical(d, BASE, REAL))[COL_OF.index(col - 1)]


def run_pulse(c0, Q, vinj, tmax=60.):
    """vinj [mL] per component (amount injected = vinj_i x feed concentration_i); 1 s steps; returns t [min], outlet (n, 2)"""
    c = copy.deepcopy(c0); c.init(Q, 1.0, Mo.NX); n_inj = np.broadcast_to(np.asarray(vinj, float), (2,)) / Q * 60; y = []
    for n in range(int(tmax * 60)):
        f = np.clip(n_inj - n, 0., 1.)                        # fractional last second of the injection
        cin = CF_P * f; y.append(c.step(cin, cin))
    return np.arange(1, len(y) + 1) / 60., np.array(y)


def latecut(t, y):
    """purity / recovery of everything eluting after the cut"""
    dt = np.diff(t, prepend=0)[:, None]; m = np.cumsum((y * dt)[::-1], 0)[::-1]; tot = m[0]
    return [dict(t=float(t[i]), pur=100 * m[i, 1] / m[i].sum(), rec=100 * m[i, 1] / tot[1]) for i in range(0, len(t), 6) if m[i].sum() > 1e-9]


def path(t, y, Q, Vp, Vm, n=1.):
    """pulse path outside the column: plug volume Vp [mL] plus a dispersed volume Vm [mL] = n tanks in series (gamma impulse response)"""
    from scipy.stats import gamma
    yd = np.stack([np.interp(t - Vp / Q, t, y[:, i], left=0) for i in (0, 1)], 1)
    if Vm <= 1e-4: return yd
    dt = t[1] - t[0]; tau = np.arange(0, 8 * Vm / Q + dt, dt); k = gamma.pdf(tau + dt / 2, a=max(n, .3), scale=Vm / (max(n, .3) * Q)); k /= k.sum()
    return np.stack([np.convolve(yd[:, i], k)[:len(t)] for i in (0, 1)], 1)


def fit_path(d, data, free_bo=True):
    """least squares on the HPAEC fractions of all four pulses; x = (Vp, Vm, n[, Bo factor col 1..4]); returns x, sd, rms per pulse"""
    from scipy.optimize import least_squares
    cols = {col: column(d, col) for col, _ in SEL}
    def res(x):
        r = []
        for (col, pul), (Q, vinj, tm, ym) in zip(SEL, data):
            c = copy.deepcopy(cols[col])
            if free_bo: c.Bo = c.Bo * x[3 + col - 1]
            t, y = run_pulse(c, Q, vinj, tmax=tm.max() + 3); r.append((frac_cont(t, path(t, y, Q, x[0], x[1], x[2]), tm) - ym).ravel())
        return np.concatenate(r)
    x0 = np.array([7., 5., 8.] + ([1.] * 4 if free_bo else [])); lo = [0, 0, .5] + ([.2] * 4 if free_bo else []); hi = [20, 15, 60] + ([5] * 4 if free_bo else [])
    s = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-2, x_scale=[3, 2, 5] + ([.3] * 4 if free_bo else []))
    r = res(s.x); n = [2 * len(dd[2]) for dd in data]; k = np.cumsum([0] + n)
    J = s.jac; dof = max(len(r) - len(s.x), 1); cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
    return s.x, np.sqrt(np.diag(cov)), [float(np.sqrt(np.mean(r[k[i]:k[i + 1]] ** 2))) for i in range(4)]


_PC = list(csv.DictReader(open(os.path.join(DATA, "earlier", "pulse_conditions_2025.csv"), encoding="utf-8")))
QW = {r["pulse"]: float(r["Q_weighed_mL_min"]) for r in _PC}; QS = {r["pulse"]: float(r["Q_set_mL_min"]) for r in _PC}   # weighed / set flow [mL/min]
EIDX = {COL_OF[j] + 1: BASE["RPERM"][j] for j in range(4)}            # physical column -> porosity index i of e_i


def frac_cont(t, y, tm, s=0.):
    """mean of y over the 1-min fractions centred at tm + s (continuous in s)"""
    tt = np.concatenate([[0.], t]); F = np.vstack([np.zeros(y.shape[1]), np.cumsum(y, 0) * (t[1] - t[0])]); a = np.asarray(tm) + s
    return np.stack([(np.interp(a + .5, tt, F[:, i]) - np.interp(a - .5, tt, F[:, i])) for i in range(y.shape[1])], 1)


def stage1_fit(d, flows="weighed", offset=False):
    """porosity of each column from its own pulse (columns of the estimate d except the porosity; mean porosity EPS); path common.
    flows: weighed or set flow rates; offset: a common clock offset s [min] of the noted sample times, fitted on P1-P5"""
    from scipy.optimize import least_squares
    sel = SEL + (SEL_TEST if offset else []); data = pulse_data(sel, flows); cache = {}
    def sim(k, e):
        key = (k, round(float(e), 12))
        if key not in cache:
            (col, pul), (Q, vinj, tm, ym) = sel[k], data[k]; eps = [Mo.EPS] * 4; eps[EIDX[col]] = float(e)
            c = Mo.columns(Mo.physical(d, BASE, REAL, eps=eps))[COL_OF.index(col - 1)]; cache[key] = run_pulse(c, Q, vinj, tmax=tm.max() + 4)
        return cache[key]
    def unpack(x):
        e = {1: Mo.EPS + x[0], 2: Mo.EPS + x[1], 3: Mo.EPS + x[2], 4: Mo.EPS - x[0] - x[1] - x[2]}; return e, x[3:6], (x[6] if offset else 0.)
    def res(x):
        e, (Vp, Vm, n), s_ = unpack(x); r = []
        for k, ((col, pul), (Q, vinj, tm, ym)) in enumerate(zip(sel, data)):
            t, y = sim(k, e[col]); r.append((frac_cont(t, path(t, y, Q, Vp, Vm, n), tm, s_) - ym).ravel())
        return np.concatenate(r)
    x0 = [-.07, 0., .03, 1., 8., 40.] + ([0.] if offset else []); lo = [-.15] * 3 + [0, 0, .5] + ([-2.] if offset else []); hi = [.15] * 3 + [20, 15, 80] + ([2.] if offset else [])
    s = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-3, x_scale=[.02] * 3 + [1, 1, 10] + ([.2] if offset else []))
    r = res(s.x); dof = max(len(r) - len(s.x), 1); cov = np.linalg.pinv(s.jac.T @ s.jac) * (r @ r) / dof
    A = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]]); ce = A @ cov[:3, :3] @ A.T
    e, (Vp, Vm, n), s_ = unpack(s.x); n_ = [2 * len(dd[2]) for dd in data]; k_ = np.cumsum([0] + n_)
    out = dict(flows=flows, offset=float(s_), sd_offset=float(np.sqrt(cov[6, 6])) if offset else 0., pulses=[p_ for _, p_ in sel],
               eps={str(c): float(e[c]) for c in (1, 2, 3, 4)}, sd_eps={str(c): float(np.sqrt(ce[c - 1, c - 1])) for c in (1, 2, 3, 4)},
               e={f"e{EIDX[c]}": float(e[c] - Mo.EPS) for c in (1, 2, 3, 4)}, path=dict(Vp=float(Vp), Vm=float(Vm), n=float(n)),
               rms={sel[i][1]: float(np.sqrt(np.mean(r[k_[i]:k_[i + 1]] ** 2))) for i in range(len(sel))})
    print(f"stage 1 ({flows} flows{', clock offset %.2f +- %.2f min' % (s_, out['sd_offset']) if offset else ''}): porosity col 1-4 "
          + " / ".join(f"{e[c]:.3f} ({out['sd_eps'][str(c)]:.3f})" for c in (1, 2, 3, 4)) + f" | path plug {Vp:.2f} mL, {Vm:.2f} mL in {n:.0f} tanks", flush=True)
    return out


def stage1(d):
    """stage 1 (weighed flows; the prior of the estimate), with the set flows and with a clock offset as checks; P1 predicted"""
    main = stage1_fit(d); main["eps_estimate"] = {str(c): float(column(d, c).eps) for c in (1, 2, 3, 4)}
    prior = {n: s0 for n, s0, _ in __import__("objective").PRIOR if n in main["e"]}
    main["prior_e"] = prior; main["d_prior_max"] = float(max(abs(main["e"][n] - prior[n]) for n in prior))
    print(f"estimate: " + " / ".join(f"{main['eps_estimate'][str(c)]:.3f}" for c in (1, 2, 3, 4)) + f"; largest change against the prior {main['d_prior_max']:.4f}", flush=True)
    # P1 (column 3, 2.48 mL/min) predicted with column 3 of stage 1 and its path
    (col, pul), (Q, vinj, tm, ym) = SEL_TEST[0], pulse_data(SEL_TEST)[0]; eps = [Mo.EPS] * 4; eps[EIDX[col]] = main["eps"][str(col)]
    c = Mo.columns(Mo.physical(d, BASE, REAL, eps=eps))[COL_OF.index(col - 1)]; t, y = run_pulse(c, Q, vinj, tmax=tm.max() + 4)
    pa = main["path"]; ymod = frac_cont(t, path(t, y, Q, pa["Vp"], pa["Vm"], pa["n"]), tm)
    mom = lambda yy: [float(np.sum(tm * Q * yy[:, i]) / np.sum(yy[:, i])) for i in (0, 1)]
    sdv = lambda yy: [float(np.sqrt(np.sum((tm * Q - mom(yy)[i]) ** 2 * yy[:, i]) / np.sum(yy[:, i]))) for i in (0, 1)]
    main["P1"] = dict(Q=Q, mom_meas=mom(ym), mom_model=mom(ymod), sd_meas=sdv(ym), sd_model=sdv(ymod), rms=float(np.sqrt(np.mean((ymod - ym) ** 2))))
    print(f"P1 predicted ({Q} mL/min): first moment over the fractions [mL] measured " + " / ".join(f"{v:.2f}" for v in main["P1"]["mom_meas"])
          + ", model " + " / ".join(f"{v:.2f}" for v in main["P1"]["mom_model"]) + f"; rms {main['P1']['rms']:.3f} g/L", flush=True)
    return dict(main, checks=dict(set_flows=stage1_fit(d, "set"), offset=stage1_fit(d, offset=True)))


def pulse_data(sel=SEL, flows="weighed"):
    """(Q, injected volume per component, fraction times, fraction concentrations) per pulse of sel; flows: weighed or set"""
    rows = list(csv.DictReader(open(os.path.join(DATA, "earlier", "pulses_2025.csv"), encoding="utf-8")))
    area = {(r["pulse"], r["component"]): float(r["area_gL_min"]) for r in csv.DictReader(open(os.path.join(DATA, "earlier", "pulse_areas_2025.csv"), encoding="utf-8"))}
    out = []
    for col, pul in sel:
        g = [r for r in rows if r["pulse"] == pul]; Q = QW[pul] if flows == "weighed" else QS[pul]
        vinj = np.array([area[(pul, k)] * Q / CF_P[i] for i, k in enumerate(("Gal", "Man"))])
        out.append((Q, vinj, np.array([float(r["t_min"]) for r in g]), np.array([[float(r["Gal"]), float(r["Man"])] for r in g])))
    return out


def check(d):
    data = pulse_data()
    mom = lambda tt, cc: (float(np.sum(tt * cc) / np.sum(cc)), float(np.sqrt(np.sum((tt - np.sum(tt * cc) / np.sum(cc)) ** 2 * cc) / np.sum(cc))))
    cut = lambda yy: (lambda mm: [dict(pur=100 * mm[i, 1] / mm[i].sum(), rec=100 * mm[i, 1] / mm[0, 1]) for i in range(len(mm))])(np.cumsum(yy[::-1], 0)[::-1])
    res = {}
    for case, free in (("A", False), ("B", True)):
        x, sx, rms = fit_path(d, data, free)
        fac = x[3:] if free else np.ones(4); sfac = sx[3:] if free else np.zeros(4)
        print(f"fit {case}: plug {x[0]:.2f} mL, dispersed {x[1]:.2f} mL in {x[2]:.1f} tanks, Bo factor col 1-4 " + " / ".join(f"{a:.2f}" for a in fac)
              + " | rms [g/L] " + " / ".join(f"{v:.3f}" for v in rms), flush=True)
        rows = []
        for (col, pul), (Q, vinj, tm, ym) in zip(SEL, data):
            c1 = column(d, col); bo_smb = list(map(float, c1.Bo)); c1.Bo = c1.Bo * fac[col - 1]
            t, y1 = run_pulse(c1, Q, vinj); yp = path(t, y1, Q, x[0], x[1], x[2])
            rows.append(dict(column=col, pulse=pul, Q=Q, vinj=vinj.tolist(), tm=tm.tolist(), ym=ym.tolist(), bo_smb=bo_smb, bo_col=list(map(float, c1.Bo)),
                             t=t[::6].tolist(), y_col=y1[::6].tolist(), y_path=yp[::6].tolist(), cut_meas=cut(ym), cut_path=cut(frac_cont(t, yp, tm)), cut_col=latecut(t, y1),
                             mom_meas=[mom(tm, ym[:, i]) for i in (0, 1)], mom_path=[mom(t, yp[:, i]) for i in (0, 1)], mom_col=[mom(t, y1[:, i]) for i in (0, 1)],
                             mom_path_frac=[mom(tm, frac_cont(t, yp, tm)[:, i]) for i in (0, 1)], rms=rms[col - 1]))   # mom_path_frac: over the analysed fractions, as measured
        res[case] = dict(x=x.tolist(), sx=sx.tolist(), rms=rms, bo_factor=fac.tolist(), s_bo_factor=sfac.tolist(), rows=rows)
    # P1: column 3 at 2.5 mL/min with the path of fit A; moments over the analysed fractions only (the first fraction is missing)
    xA = res["A"]["x"]; test = []
    for (col, pul), (Q, vinj, tm, ym) in zip(SEL_TEST, pulse_data(SEL_TEST)):
        c1 = column(d, col); t, y1 = run_pulse(c1, Q, vinj); yp = path(t, y1, Q, xA[0], xA[1], xA[2]); ymod = frac_cont(t, yp, tm)
        P5 = next(r for r in res["A"]["rows"] if r["column"] == col)
        mf = lambda yy: [mom(tm * Q, yy[:, i]) for i in (0, 1)]                 # moments in volume [mL] over the fractions
        test.append(dict(column=col, pulse=pul, Q=Q, tm=tm.tolist(), ym=ym.tolist(), y_frac_model=ymod.tolist(), t=t[::6].tolist(), y_path=yp[::6].tolist(),
                         mom_meas_V=mf(ym), mom_model_V=mf(ymod), rms=float(np.sqrt(np.mean((ymod - ym) ** 2))),
                         ref=dict(pulse=P5["pulse"], Q=P5["Q"], mom_meas_V=[(m * P5["Q"], s_ * P5["Q"]) for m, s_ in P5["mom_meas"]],
                                  mom_path_V=[(m * P5["Q"], s_ * P5["Q"]) for m, s_ in P5["mom_path"]])))
        print(f"{pul} (column {col}, {Q} mL/min) with the path of fit A: first moment / sd over the fractions [mL] measured "
              + " / ".join(f"{m:.2f} / {s_:.2f}" for m, s_ in test[-1]["mom_meas_V"]) + ", model "
              + " / ".join(f"{m:.2f} / {s_:.2f}" for m, s_ in test[-1]["mom_model_V"]) + f"; rms {test[-1]['rms']:.3f} g/L", flush=True)
    return dict(tag="paper", fits=res, test=test)


def phys(d):
    """physical constants of the four model columns and the extra-column volumes"""
    p = Mo.physical(d, BASE, REAL); cols = []
    for c in Mo.columns(p):
        cols.append(dict(L=c.L, d=c.d, eps=c.eps, H=c.H.tolist(), b=c.b.tolist(), lam=c.lam.tolist(), Bo=c.Bo.tolist(), km=np.ravel(c.km).tolist(),
                         gal_coop=list(c.gc), man_self=list(c.mc)))
    return dict(cols=cols, V2=p["V2"], V4=p["V4"], Vs=list(map(float, p["Vs"])), VD={k: d[k] for k in Mo.ECV}, d=d)


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "check"
    if w == "check": wj("pulse_check", check(params()))
    if w == "stage1": wj("pulse_porosity", stage1(params(sys.argv[2] if len(sys.argv) > 2 else "paper")))
    if w == "phys":
        for n in SETS: wj(f"phys_{n}", phys(params(n)))
