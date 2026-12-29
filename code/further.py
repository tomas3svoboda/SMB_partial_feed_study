"""Further simulations (SI section "Further simulations"). Simulation only; the paper model is not changed.
  tmb   the adsorbent of the four-column unit divided into N = 4, 8, 16 and 32 equal columns (N/4 per zone, switching time x 4/N,
        Bo and length x 4/N, the same grid spacing; ideal units without extra-column volume): the approach to the true moving bed.
        Grid check: 16 and 32 columns with twice the nodes.
  pew   partial extract withdrawal on the station model: the extract flow withdrawn in two quarters of the period only, at twice
        the mean rate (zone II flow Q_I - Q_E(t), Q_I, Q_IV and the feed per period unchanged), with constant and partial feed;
        and partial discard (extract flow unchanged, only part of it collected): upper bound from the time slices taken by purity
  hu    plate height proportional to the velocity (Bo x Q_ref / Q in every zone and column): objective over Q_ref, then at the best
        Q_ref the station curves, the batch benchmark and the flow scaling (all flow rates x s, t* / s)
python further.py <case> -> results/further_<case>.json"""
import os, sys, copy, time
from functools import partial
import numpy as np
import model as Mo
import station as St
from common import BASE, REAL, PAPER_CF, params, rj, wj, pool, at_rec, curves

Z2N = np.round(np.arange(1.50, 2.101, .04), 3)                     # zone II real flow, ideal units
NB = 60                                                            # time slices per period for the partial discard (10 s each)
EP = {"constant": np.ones(4), "first and last quarter": np.array([2., 0., 0., 2.]), "first half": np.array([2., 2., 0., 0.]),
      "second half": np.array([0., 0., 2., 2.]), "middle": np.array([0., 2., 2., 0.])}


# ------------------------------------------------------------------------------------------------ tmb
def tmb_one(a):
    q2, pr, n, nxf = a[:4]; nc = a[4] if len(a) > 4 else 30; f = 4 / n; d = params(); col = copy.deepcopy(St.mean_column(d)); col.L = col.L * f; col.Bo = col.Bo * f
    k = d["fIV2"] / 1.048; nx = max(12, int(round(Mo.NX * f * nxf)))
    r = St.ideal(col, (n // 4,) * 4, dict(QI=St.QI, QII=q2, QIV=1.350 * k, QF=St.QF), St.TP * f, St.PROF[pr], St.CF, nx=nx, ncyc=nc)
    return dict(z2=float(q2), prof=pr, n=n, nx=nx, ncyc=nc, tag=f"{n} | nx x{nxf}", pur=float(r["pur"]), tot=r["tot"], rec=float(r["rec"]), periods=r["periods"])


# ------------------------------------------------------------------------------------------------ pew
def pew_one(a, d=None):
    """station model at CSS with the extract withdrawn per quarter (EP) and the feed profile pr; flow-weighted outlets of the last cycle"""
    z2, pr, ep = a; d = params() if d is None else d; k = d["fIV2"] / 1.048; q2 = z2 * 1.868 / 1.85 * d["fII"]; QE = St.QI - q2
    p = Mo.physical(d, BASE, REAL); ring = Mo.Ring(p, St.CF, Mo.NX, None, {n: d[n] for n in Mo.ECV}); ring.loop = "closed"
    qe = QE * EP[ep]; qf = St.PROF[pr] * St.QF; q4 = 1.350 * k
    Q = dict(QI=St.QI, QII=q2, QIV=q4, QF=float(qf.mean()), parts=dict(QI=np.ones(4) * St.QI, QII=St.QI - qe, QIV=np.ones(4) * q4, QF=qf))
    acc = np.zeros(4); vE = vR = 0.; mb = np.zeros((NB, 2))
    for per in range(St.NPER):
        dts, o = Mo.run_period(ring, Q, St.TP, Mo.PF, Mo.VARDT)
        if per >= St.NPER - 4:
            tm = (np.cumsum(dts) - dts / 2) / (St.TP * 60); j = np.minimum((tm * 4).astype(int), 3)
            wE = qe[j] * dts; wR = (St.QI - qe[j] + qf[j] - q4) * dts
            acc[:2] += (o[:, :2] * wE[:, None]).sum(0); acc[2:] += (o[:, 2:4] * wR[:, None]).sum(0); vE += wE.sum(); vR += wR.sum()
            np.add.at(mb, np.minimum((tm * NB).astype(int), NB - 1), o[:, :2] * wE[:, None])
    e = acc[:2] / vE; r = acc[2:] / vR; Tc = 4 * St.TP * 60; m0 = St.QF * St.CF[1] * Tc
    return dict(z2=float(z2), prof=pr, ep=ep, tag=ep, pur=float(100 * e[1] / e.sum()), tot=float(e.sum()), rec=float(100 * acc[1] / m0),
                raf_pur_gal=float(100 * r[0] / r.sum()), qII_min=float((St.QI - qe).min()), qIII_max=float((St.QI - qe + qf).max()),
                bins_G=(100 * mb[:, 0] / m0).tolist(), bins_M=(100 * mb[:, 1] / m0).tolist())


def discard(rows, R0):
    """partial discard of the extract (flow unchanged): the time slices of the period collected in the order of their purity, which
    bounds every discard strategy from above (least galactose for a given mannose); best over the zone II flow rates at recovery R0"""
    best = np.nan
    for r in rows:
        g, m = np.array(r["bins_G"]), np.array(r["bins_M"]); o = np.argsort(-m / np.maximum(g + m, 1e-30))
        cg, cm = np.cumsum(g[o]), np.cumsum(m[o])                     # cumulative, in % of the mannose fed
        if cm[-1] < R0: continue
        k = int(np.searchsorted(cm, R0)); w = R0 / cm[0] if k == 0 else (R0 - cm[k - 1]) / (cm[k] - cm[k - 1])
        G = (cg[k - 1] if k else 0.) + w * g[o][k]; best = np.nanmax([best, 100 * R0 / (R0 + G)])
    return float(best)


# ------------------------------------------------------------------------------------------------ hu
def score_one(qref):
    import objective as Ob
    d = params()
    if qref is not None: d["Bo_qref"] = float(qref)
    return float(Ob.score(d, cf=list(PAPER_CF)))


def hu_station(a):
    z2, pr, qref, s = a; d = params(); d["Bo_qref"] = qref
    r = St.steady((z2, pr, {"s": s}), d=d); r.update(qref=qref, s=s); return r


def hu_batch(a):
    var, Q, qref = a; d = params()
    if qref is not None: d["Bo_qref"] = qref
    r = St.batch_one((var, Q), d); return dict(var=var, Q=Q, qref=qref, vinj=r["vinj"], t_cycle=r["t_cycle"], eluent_per_feed=r["eluent_per_feed"],
                                                at_rec={f"{R0}": at_rec(r["curve"], R0) for R0 in (5, 10, 20)})


def case(name):
    if name == "tmb":
        L = [(q, pr, n, 1) for n in (4, 8, 16, 32) for pr in ("constant", "pulsed") for q in Z2N] + \
            [(q, pr, n, 2) for n in (16, 32) for pr in ("constant", "pulsed") for q in Z2N]
        C = [(q, pr, n, 1, nc) for n in (4, 32) for pr in ("constant", "pulsed") for q in (1.70, 1.86) for nc in (30, 45)]   # convergence check
        R = pool(tmb_one, L + C); R, RC = R[:len(L)], R[len(L):]
        cd = max(abs(a["pur"] - b["pur"]) for a, b in zip(RC[0::2], RC[1::2]))
        return dict(rows=R, at_rec=curves(R), conv=RC, conv_dpur_max=cd)
    if name == "pew":
        L = [(z, pr, ep) for ep in EP for pr in ("constant", "pulsed") for z in St.Z2]
        R = pool(pew_one, L)
        dc = {pr: {f"{R0}": discard([r for r in R if r["ep"] == "constant" and r["prof"] == pr], R0) for R0 in (5, 10, 20)} for pr in ("constant", "pulsed")}
        for r in R: r.pop("bins_G"), r.pop("bins_M")
        return dict(rows=R, at_rec=curves(R, keys=("ep", "prof")), discard=dc, nbins=NB)
    if name == "hu":
        QR = (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4)
        J = pool(score_one, [None] + list(QR), nw=6); J0, Jq = J[0], dict(zip(QR, J[1:]))
        x = np.array(QR); y = np.array([Jq[q] for q in QR]); i = int(np.argmin(y)); qb = float(x[i])
        if 0 < i < len(x) - 1:                                  # parabola through the best grid point and its neighbours
            c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2); qb = float(np.clip(-c[1] / (2 * c[0]), x[i - 1], x[i + 1])) if c[0] > 0 else qb
        qb = round(qb, 3)
        Jb = score_one(qb)
        S = [(z, pr, qb, s) for s in (1.0, 0.8, 1.25) for pr in ("constant", "pulsed") for z in St.Z2]
        RS = pool(hu_station, S)
        B = pool(hu_batch, [(v, q, qr) for qr in (None, qb) for v, q in (("fittings", 1.25), ("series4_fittings", 1.25), ("series4_fittings", St.QI))], nw=6)
        at10 = {f"{s} | {pr}": at_rec([r for r in RS if r["s"] == s and r["prof"] == pr], 10) for s in (1.0, 0.8, 1.25) for pr in ("constant", "pulsed")}
        return dict(J0=J0, J=Jq, qref=qb, Jbest=Jb, station=RS, at10=at10, batch=B)
    raise ValueError(name)


if __name__ == "__main__":
    w = sys.argv[1]; t0 = time.time(); res = case(w); res["elapsed_min"] = (time.time() - t0) / 60; wj(f"further_{w}", res)
    print(f"{w}: {(time.time() - t0) / 60:.1f} min", flush=True)
