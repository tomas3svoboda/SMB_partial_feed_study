"""Single-column check of the station model against the 2025 pulses (not in the fit; SI section "Single-column pulses"),
and the physical constants of an estimate (parameter tables of the paper and the SI).
For each pulse (P3 column 1, P2 column 2, P5 column 3, P4 column 4) the fitted model column of that physical column is run alone
at the pulse flow with the pulse feed (6.70 / 9.06 g/L; injected amount from the mass balance of the HPAEC fractions). The path
outside the column (plug Vp + gamma-dispersed volume Vm in n tanks) is fitted on the fractions of all four pulses: fit A with the
columns as estimated, fit B with a Bo factor per column as well (used for the uneven-dispersion case C2 of station.py).
python pulses.py check   -> results/pulse_check.json
python pulses.py phys    -> results/phys_<set>.json for every parameter set"""
import os, sys, csv, copy
import numpy as np
import model as Mo
from common import BASE, REAL, DATA, SETS, params, wj

CF_P = np.array([6.698647269445965, 9.056591277366559])      # pulse feed [g/L] (HPAEC of the 2025 pulse feed)
SEL = [(1, "P3"), (2, "P2"), (3, "P5"), (4, "P4")]           # physical column, pulse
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


def frac_mean(t, y, tm):
    return np.array([[np.mean(y[(t >= a - .5) & (t < a + .5), i]) for i in (0, 1)] for a in tm])


def fit_path(d, data, free_bo=True):
    """least squares on the HPAEC fractions of all four pulses; x = (Vp, Vm, n[, Bo factor col 1..4]); returns x, sd, rms per pulse"""
    from scipy.optimize import least_squares
    cols = {col: column(d, col) for col, _ in SEL}
    def res(x):
        r = []
        for (col, pul), (Q, vinj, tm, ym) in zip(SEL, data):
            c = copy.deepcopy(cols[col])
            if free_bo: c.Bo = c.Bo * x[3 + col - 1]
            t, y = run_pulse(c, Q, vinj, tmax=tm.max() + 3); r.append((frac_mean(t, path(t, y, Q, x[0], x[1], x[2]), tm) - ym).ravel())
        return np.concatenate(r)
    x0 = np.array([7., 5., 8.] + ([1.] * 4 if free_bo else [])); lo = [0, 0, .5] + ([.2] * 4 if free_bo else []); hi = [20, 15, 60] + ([5] * 4 if free_bo else [])
    s = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-2, x_scale=[3, 2, 5] + ([.3] * 4 if free_bo else []))
    r = res(s.x); n = [2 * len(dd[2]) for dd in data]; k = np.cumsum([0] + n)
    J = s.jac; dof = max(len(r) - len(s.x), 1); cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
    return s.x, np.sqrt(np.diag(cov)), [float(np.sqrt(np.mean(r[k[i]:k[i + 1]] ** 2))) for i in range(4)]


def pulse_data():
    """(Q, injected volume per component, fraction times, fraction concentrations) per pulse of SEL"""
    rows = list(csv.DictReader(open(os.path.join(DATA, "earlier", "pulses_2025.csv"), encoding="utf-8")))
    area = {(r["pulse"], r["component"]): float(r["area_gL_min"]) for r in csv.DictReader(open(os.path.join(DATA, "earlier", "pulse_areas_2025.csv"), encoding="utf-8"))}
    out = []
    for col, pul in SEL:
        g = [r for r in rows if r["pulse"] == pul]; Q = float(g[0]["Q_mL_min"])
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
                             t=t[::6].tolist(), y_col=y1[::6].tolist(), y_path=yp[::6].tolist(), cut_meas=cut(ym), cut_path=cut(frac_mean(t, yp, tm)), cut_col=latecut(t, y1),
                             mom_meas=[mom(tm, ym[:, i]) for i in (0, 1)], mom_path=[mom(t, yp[:, i]) for i in (0, 1)], mom_col=[mom(t, y1[:, i]) for i in (0, 1)], rms=rms[col - 1]))
        res[case] = dict(x=x.tolist(), sx=sx.tolist(), rms=rms, bo_factor=fac.tolist(), s_bo_factor=sfac.tolist(), rows=rows)
    return dict(tag="paper", fits=res)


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
    if w == "phys":
        for n in SETS: wj(f"phys_{n}", phys(params(n)))
