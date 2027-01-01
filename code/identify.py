"""Local identifiability of an estimate (paper Section 3.3; SI section "Identifiability of the parameters").
The objective F of objective.score is written as a sum of squared residuals, F = sum_k r_k^2 (HPLC sample components, RI points of
every period or cycle, the 2025 runs, the step test, the prior), each scaled by the weight and the mean of its term, so that
sum r^2 reproduces F exactly (checked). Its sensitivities to the estimated parameters are central differences in relative units
(d r / d ln theta; porosity deviations relative to the porosity of the column). From them:
  - collinearity index of the whole parameter set and of every subset (Brun et al. 2001): gamma = 1 / sqrt(min eig) of the
    sensitivity matrix with columns of unit length; gamma > 10-15 marks parameters whose effects the others compensate;
  - the Gauss-Newton Hessian A = S'S (data, and data + prior), its eigen-directions, and the relative change of every parameter
    that raises F by 1 alone and with all others re-estimated (quadratic profile);
  - the cluster-robust sandwich covariance of the weighted least-squares estimate (clusters: HPLC samples, RI periods and cycles,
    runs), correlations and approximate 95 % intervals;
  - the sensitivities of the predicted extract purity at 10 % recovery (constant and partial feed, station.py steady) and their
    linearised standard errors.
python identify.py <set>   (paper | free | ...)   -> results/identify_<set>.json"""
import sys, json, itertools, time
import numpy as np
import objective as O
from objective import DAT, G2, G5, SEG, IE, RIC5, RI_FIT, PRIOR, PULSED, hplc2, hplc3, hplc5, sim, history, warm, avg, pu
from common import SETS, params, wj, pool, at_rec
import estimate as E
import model as Mo

H_REL = dict(aG=5e-4, aM=5e-4)                                   # relative step; others H0
H0 = 5e-3
KP = 4                                                           # step of the prediction sensitivities: KP x the step of the residuals,
P_STEP = dict(fII=5e-4, fIV=1e-3, fIV2=1e-3, aG=2e-4, aM=2e-4)  # except for the flow and Henry factors (relative step)


def names(name):
    s = SETS[name]; vatt = s["VATT"]; lang = name.startswith("langmuir"); fx = s.get("fixed", {})
    if fx: return [n for n, lo, hi in E.B_ALL + (E.B_LANG if lang else []) if n not in fx], None   # fittings fixed (protocol.py)
    return [n for n, lo, hi in E.B_ALL + (E.B_SPLIT if vatt else E.B_FREE) + (E.B_LANG if lang else [])], vatt


def full(d, vatt):
    """estimated parameters -> complete parameter dict of the model"""
    d = dict(d)
    if vatt: d["VDO"] = vatt * d["sout"]; d["VDN"] = vatt * (1 - d["sout"])
    d["e3"] = -(d["e0"] + d["e1"] + d["e2"]); return d


def residuals(d, cf, masks=None, const=False):
    """residual groups (term, cluster, r) with sum r^2 = objective.score(d, cf=cf, const=const); mirrors objective.score (no leak);
    const: the objective Jc of the constant-feed data (every partial-feed sample, fraction and RI cycle removed).
    masks None: the RI points compared are those where model and data are finite (as in the objective), returned with R;
    masks given (those of the estimate): the same points for every parameter vector, so that the residual vectors align (the model
    time grid of a period ends a few seconds earlier or later with other parameters; there the last model value is used)"""
    D, D3, D5, HP = DAT["D2"], DAT["D3"], DAT["D5"], DAT["HP"]
    out = sim(d, history(d), warm(), list(cf), to=.9); R = []; base = masks is None; masks = {} if base else masks
    right = np.nan if base else None
    def fin(key, *arrs):
        if base: masks[key] = np.logical_and.reduce([np.isfinite(a) for a in arrs])
        return masks[key]
    add = lambda term, cl, w, x: R.append((term, cl, np.sqrt(w) * np.asarray(x, float).ravel()))
    clip = lambda x, c: np.sign(x) * np.minimum(np.abs(x), c)
    # -- A: 15-16 Dec
    m = {i: np.array([np.interp(G2, out[i][1], out[i][2][:, 2 * c] + out[i][2][:, 2 * c + 1], right=right) for c in (0, 1)]) for i in D if i < len(out)}
    e = {}; rr = []; num = den = 0
    for n, rg, free in SEG:
        rg = [i for i in rg if i in D]
        for i in rg: e[i] = np.where(fin(f"Ae{i}", d["G"] * m[i][0] - D[i][0]), d["G"] * m[i][0] - D[i][0], np.nan)
        if free: o = np.nanmean([np.nanmean(e[i]) for i in rg]); e.update({i: e[i] - o for i in rg})
        a = np.concatenate([m[i][1] for i in rg]); b = np.concatenate([D[i][1] for i in rg]); k = fin(f"Ar{n}", a, b)
        a, b = a[k] - a[k].mean(), b[k] - b[k].mean(); num += a @ b; den += a @ a; rr.append((n, a, b))
    gr = float(np.clip(num / den, 80, 125))
    for i, v in e.items():
        k = masks[f"Ae{i}"]; add("A extract RI", f"A{i}", 1 / (len(e) * k.sum()), v[k] / (.1 if i >= 48 else .2))
    for n, a, b in rr: add("A raffinate RI", f"A {n}", .5 / (len(rr) * len(a)), (gr * a - b) / 25)
    H2 = hplc2(out); x2 = {n: [(H2[n][c] - v[c]) / (.05 * v[c] + .004) for c in (0, 1)] for n, v in HP["j2"].items()}
    for n, x in x2.items(): add("A HPLC", n, 1 / (2 * len(x2)), clip(np.array(x), 8))
    # -- B: 16 Dec evening, first partial-feed cycle
    D3u = {i: y for i, y in D3.items() if not const or i in IE}
    for i, y in D3u.items():
        q = [np.interp(G2, out[i][1], out[i][2][:, 2 * c] + out[i][2][:, 2 * c + 1], right=right) for c in (0, 1)]
        v = d["G"] * q[0] - y[0]; k = fin(f"Be{i}", v); add("B extract RI", f"B{i}", 2 / (len(D3u) * k.sum()), v[k] / .8)
        z = gr * q[1] - y[1]; k = fin(f"Br{i}", z); add("B raffinate RI", f"B{i}r", .5 / (len(D3u) * k.sum()), (z[k] - z[k].mean()) / 40)
    N3 = hplc3(out); x3 = {n: [(N3[n][c] - v[c]) / (.05 * v[c] + .01) for c in (0, 1)] for n, v in HP["j3"].items() if not const or n in ("Ext_7", "Raf_4")}
    for n, x in x3.items(): add("B HPLC", n, 2 / (2 * len(x3)), clip(np.array(x), 10))
    # -- C: 17-18 Dec, 2025 runs, step test
    M = hplc5(d, out); x5 = {n: [(M[n][c] - v[c]) / (.05 * v[c] + .01) for c in (0, 1)] for n, v in HP["j5"].items() if not const or n not in PULSED}
    for n, x in x5.items(): add("C HPLC", n, 2 / (2 * len(x5)), clip(np.array(x), 10))
    z = lambda y: y - np.nanmin(y)
    RIu = ("Ext_11",) if const else RI_FIT
    for n in RIu:
        i0 = RIC5[n]; mo = [np.array([np.interp(G5, out[i][1], out[i][2][:, 2 * c] + out[i][2][:, 2 * c + 1]) for c in (0, 1)]) for i in range(i0, i0 + 4)]
        v = np.concatenate([d["G"] * z(m_[0]) - z(y[0]) for m_, y in zip(mo, D5[n])])
        add("C extract RI", n, 2 / (len(RIu) * len(v)), v / .8)
        a = np.concatenate([z(m_[1]) for m_ in mo]); b = np.concatenate([z(y[1]) for y in D5[n]]); g_ = float(np.clip(a @ b / (a @ a), 80, 125)); w = g_ * a - b
        add("C raffinate RI", n + "r", .5 / (len(RIu) * len(w)), (w - w.mean()) / 40)
    OLD = DAT["OLD"]
    for n, (lo, q1, q2, q4, qf, T, cf_, (mp, mt)) in OLD.items():
        oo = sim(d, [(lo, q2 * d["fII"], q4 * d["fIV"], q1 - q2 * d["fII"], np.ones(4) * qf, T)] * 44, None, cf_); m_ = avg(oo, 40, 0, 4 * T - .02)
        add("2025 runs", n, 1 / len(OLD), [(pu(m_) - mp) / 2., ((m_[0] + m_[1]) / mt - 1) / .15])
    t1 = sim(d, [("closed", 1.928 * d["fII"], 1.330 * d["fIV"], 2.284 - 1.928 * d["fII"], np.ones(4) * .362, 330.)], None, [5.98, 8.80])[0]
    tg, y1 = D5["Exp1"]; m1 = np.interp(tg - 15.5 / 60, t1[1] / 60, t1[2][:, 2] + t1[2][:, 3], left=0)
    g1 = float(np.clip(m1 @ y1 / (m1 @ m1), 60, 140)); add("step test", "Exp1", .5 / len(y1), (g1 * m1 - y1) / 25)
    for n, s0, sd in PRIOR:
        if n in d: add("prior", "prior " + n, .05, [(d[n] - s0) / sd])
    return (R, masks) if base else R


def _res(a):
    d, cf, masks, const = a; return np.concatenate([r for _, _, r in residuals(d, cf, masks, const)])


def _pred(a):
    """purity and recovery at cyclic steady state (station.steady) for (zone II set, feed mode, parameters)"""
    import station as St
    z2, prof, d = a; return St.steady((z2, prof, {}), d=d)


Z_PRED = dict(constant=(1.92, 1.94, 1.96, 1.98, 2.00, 2.02, 2.04), pulsed=(1.88, 1.90, 1.92, 1.94, 1.96, 1.98, 2.00))   # zone II set values around 10 % recovery


def pred10(rows):
    return {p: at_rec([r for r in rows if r["prof"] == p], 10.) for p in Z_PRED}


def main(name):
    t0 = time.time(); s = SETS[name]; P, vatt = names(name); cf = s["cf"]
    const = s["objective"] == "Jc"                                                # estimate on the constant-feed data only
    d0 = params(name); th = np.array([d0[n] for n in P])
    sc = np.array([(Mo.EPS + th[j]) if n in ("e0", "e1", "e2") else th[j] for j, n in enumerate(P)])   # scale of the relative change
    h = np.array([H_REL.get(n, H0) for n in P])
    R0, MK = residuals(full(d0, vatt), cf, const=const); r0 = np.concatenate([r for _, _, r in R0])
    J_chk = float(O.score(full(d0, vatt), cf=cf, const=const)); print(f"{name}: sum r^2 {r0 @ r0:.6f}, objective {J_chk:.6f}, stored {s['J']:.6f}", flush=True)
    assert abs(r0 @ r0 - J_chk) < 1e-8 * J_chk
    r0b = _res((full(d0, vatt), cf, MK, const)); assert np.array_equal(r0b, r0) or np.max(np.abs(r0b - r0)) < 1e-12   # fixed masks reproduce the estimate
    term = np.concatenate([[t] * len(r) for t, _, r in R0]); clus = np.concatenate([[c] * len(r) for _, c, r in R0])
    L = []
    for j in range(len(P)):
        for sgn in (1, -1):
            dd = dict(d0, **dict(zip(P, th))); dd[P[j]] = th[j] + sgn * h[j] * sc[j]; L.append((full(dd, vatt), cf, MK, const))
    RR = pool(_res, L); print(f"{len(L)} perturbed objectives: {(time.time() - t0) / 60:.1f} min", flush=True)
    rp, rm = np.array(RR[0::2]), np.array(RR[1::2])
    S = ((rp - rm) / (2 * h[:, None])).T                                         # d r / d ln theta, rows = residuals
    nonlin = [float(np.linalg.norm(rp[j] - 2 * r0 + rm[j]) / max(np.linalg.norm(rp[j] - rm[j]), 1e-30)) for j in range(len(P))]
    pri = term == "prior"; Sd, rd = S[~pri], r0[~pri]
    grad = 2 * S.T @ r0                                                          # dF / d ln theta at the estimate
    A_d, A = Sd.T @ Sd, S.T @ S
    # collinearity index (Brun et al. 2001) on the data sensitivities
    Sn = Sd / np.linalg.norm(Sd, axis=0)
    gam = lambda K: float(1 / np.sqrt(max(np.linalg.eigvalsh(Sn[:, K].T @ Sn[:, K]).min(), 1e-300)))
    p = len(P); g_all = gam(list(range(p)))
    Sa = S / np.linalg.norm(S, axis=0); g_prior = float(1 / np.sqrt(max(np.linalg.eigvalsh(Sa.T @ Sa).min(), 1e-300)))   # with the prior rows
    worst = {k: max(((gam(list(K)), [P[i] for i in K]) for K in itertools.combinations(range(p), k)), key=lambda x: x[0]) for k in (2, 3)}
    # largest subsets with gamma below 10 (greedy removal of the parameter whose removal lowers gamma most)
    keep = list(range(p)); drop = []
    while len(keep) > 1 and gam(keep) > 10:
        j = min(keep, key=lambda j: gam([i for i in keep if i != j])); keep.remove(j); drop.append((P[j], gam(keep)))
    # eigen-directions
    def eig(Am):
        w, V = np.linalg.eigh(Am); o = np.argsort(w)
        return [dict(lam=float(w[k]), dln_for_dF1=float(1 / np.sqrt(max(w[k], 1e-300))),
                     vec={P[i]: float(V[i, k]) for i in np.argsort(-np.abs(V[:, k]))[:6]}) for k in o]
    Ai = np.linalg.inv(A)
    one = {P[j]: dict(alone=float(1 / np.sqrt(A[j, j])), profile=float(np.sqrt(Ai[j, j]))) for j in range(p)}   # relative change for dF = 1
    # cluster-robust sandwich of the weighted least-squares estimate (residuals carry their weights)
    B = np.zeros((p, p))
    for c in np.unique(clus[~pri]):
        k = (clus == c) & ~pri; u = S[k].T @ r0[k]; B += np.outer(u, u)
    C = Ai @ B @ Ai; sd_rel = np.sqrt(np.diag(C)); corr = C / np.outer(sd_rel, sd_rel)
    sd_abs = sd_rel * sc
    hi_corr = sorted(((float(corr[i, j]), P[i], P[j]) for i in range(p) for j in range(i + 1, p) if abs(corr[i, j]) > .8), key=lambda x: -abs(x[0]))
    print(f"collinearity index of all {p}: {g_all:.1f} (with the prior {g_prior:.1f}); worst pair {worst[2][0]:.1f} {worst[2][1]}, triple {worst[3][0]:.1f} {worst[3][1]}", flush=True)
    print("removed for gamma < 10: " + ", ".join(f"{n} ({g:.1f})" for n, g in drop), flush=True)
    for j, n in enumerate(P):
        print(f"  {n:5s} {th[j]:9.4g}  sd {sd_abs[j]:8.3g} ({100 * sd_rel[j]:6.2f} %)  dF=1: alone {100 * one[n]['alone']:7.3f} %, profile {100 * one[n]['profile']:7.2f} %"
              f"  |S| {np.linalg.norm(Sd[:, j]):8.2f}  nonlin {nonlin[j]:.3f}  dF/dln {grad[j]:+.3f}", flush=True)
    for e_ in eig(A)[:3]: print(f"  eig {e_['lam']:.3g}  dln(dF=1) {e_['dln_for_dF1']:.3f}  {e_['vec']}", flush=True)
    # predictions: purity at 10 % recovery, sensitivities and linearised standard error
    import station as St
    PL = [(z, pr, full(d0, vatt)) for pr, zz in Z_PRED.items() for z in zz]
    base = pred10(pool(_pred, PL)); G = np.zeros((2, p)); hp = np.array([P_STEP.get(n, KP * h[j]) for j, n in enumerate(P)])
    LL = []
    for j in range(p):
        for sgn in (1, -1):
            dd = dict(d0, **dict(zip(P, th))); dd[P[j]] = th[j] + sgn * hp[j] * sc[j]; LL += [(z, pr, full(dd, vatt)) for pr, zz in Z_PRED.items() for z in zz]
    RP = pool(_pred, LL); nz = sum(len(v) for v in Z_PRED.values())
    for j in range(p):
        a_, b_ = pred10(RP[(2 * j) * nz:(2 * j + 1) * nz]), pred10(RP[(2 * j + 1) * nz:(2 * j + 2) * nz])
        G[:, j] = [(a_[k] - b_[k]) / (2 * hp[j]) for k in ("constant", "pulsed")]
    gain = G[1] - G[0]
    sdp = dict(constant=float(np.sqrt(G[0] @ C @ G[0])), pulsed=float(np.sqrt(G[1] @ C @ G[1])), gain=float(np.sqrt(gain @ C @ gain)))
    print(f"prediction at 10 % recovery: {base}, linearised sd {sdp}; {(time.time() - t0) / 60:.1f} min", flush=True)
    wj(f"identify_{name}", dict(set=name, params=P, theta=th.tolist(), scale=sc.tolist(), step=h.tolist(), J=float(r0 @ r0), J_stored=s["J"],
                               n_res=int(len(r0)), n_data=int((~pri).sum()), n_clusters=int(len(np.unique(clus[~pri]))), nonlin=nonlin,
                               grad=grad.tolist(), gamma_all=g_all, gamma_with_prior=g_prior, gamma_worst={k: dict(gamma=v[0], params=v[1]) for k, v in worst.items()},
                               gamma_drop=drop, gamma_keep=[P[i] for i in keep], eig_data=eig(A_d), eig=eig(A), dF1=one,
                               sd_rel=sd_rel.tolist(), sd=sd_abs.tolist(), corr=corr.tolist(), high_corr=hi_corr, S_norm=np.linalg.norm(Sd, axis=0).tolist(),
                               terms={t: float(np.sum(r0[term == t] ** 2)) for t in np.unique(term)},
                               pred10=base, pred_sens=dict(constant=G[0].tolist(), pulsed=G[1].tolist()), pred_sd=sdp, minutes=(time.time() - t0) / 60))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
