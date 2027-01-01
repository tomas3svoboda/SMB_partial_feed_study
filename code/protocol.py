"""Estimation protocol of the station model (paper Section 3.3; SI sections "Estimation protocol" and "Column fittings and
alternative formulations").
Formulation: linear isotherm, a porosity per column (mean EPS), measured feed, the column fittings fixed by the plumbing
(V_in = 0: short inlet tube onto the fixed upper end piece; V_out = 1.0 mL: outlet tube, middle of 0.5-1.5 mL); the SMB data do not
separate the fittings from the bed retention (identify.py, set free) nor their division (set paper). 20 parameters (estimate.B_ALL)
scaled to their bounds, u in [0, 1]; objective F of objective.score with the weak prior. Fixed in advance:
  screen      N_S points of a scrambled Sobol sequence (seed SEED_S) over the bound box; objective F of each.
  local <k>   trust-region reflective least squares (scipy.optimize.least_squares, method trf) on the residual vector of F
              (identify.residuals; sum r^2 = F) from start k: the K_LOC best screening points that are at least D_MIN apart
              (Euclidean distance of u / sqrt(20)), and the centre of the box (last start). Jacobian by forward differences in u
              (step H_U, H_U_STEEP for the Henry factors; backward at the upper bound), x_scale from the Jacobian; at most MAX_NFEV
              evaluations of the residual vector and T_MAX minutes. The compared RI points are those of the start point (identify.residuals masks);
              F of every end point is evaluated again with objective.score.
  collect     end points, their F, the spread of the runs that reach the best F within DF_SAME, and the station model of the
              data package (estimates/parameter_sets.json, set paper) evaluated in the same way.
env PROTOCOL_OBJ=Jc (or PROTOCOL_CASE=const): the same for the objective of the constant-feed data (estimate of the model test),
files protocol_const_*.
Alternative formulations (env PROTOCOL_CASE, CASES_P): V_out 0.5 or 2.0 mL, V_in and V_out free, the modified Langmuir isotherm
(linear or constant-feed objective). These are estimated by the same local method from one start, the lower-F of (a) the
station estimate (estimates/protocol.json) with the extra parameters of the case taken from its previous set, and (b) the previous
set of the case (estimates/parameter_sets.json) with the fittings of the case imposed; for the Langmuir isotherm, start (a) has a small
Langmuir term (factors on H_i at their lower bound, q_s factor 1) and keeps the Henry constants of the station estimate; ftol FTOL_R, time budget T_REF.
  refine      -> results/protocol_<case>_refine.json
  ends        predicted extract purity at 10 % recovery (identify.py: cyclic steady state, constant and partial feed) at every end
              point of the local runs within DF_END of the best F, and the spread of their parameters -> results/protocol[_const]_ends.json
  register    estimates/parameter_sets.json from the protocol results (station, const, the refined cases); the previous file is kept
              as estimates/parameter_sets_previous.json; estimates/protocol_refine.json: the runs of the refined cases (start, status, history)
python protocol.py screen | local <k> | collect | ends | refine | register | refines     (screen: env NW processes; local: one process each, in parallel)
  -> results/protocol[_const]_screen.json, results/protocol[_const]_local_<k>.json, estimates/protocol[_const].json"""
import os, sys, json, time
import numpy as np
import objective as O
import estimate as E                                         # parameters and bounds (estimate.B_ALL, B_FREE, B_LANG)
from identify import residuals
from common import SETS, EST, NW, BASE, params, wj, rj, pool

N_S, SEED_S = 256, 20261231                                  # screening: scrambled Sobol points, seed
K_LOC, D_MIN = 10, 0.15                                      # local starts from the screening, minimum distance between them
H_U, H_U_STEEP = 1e-3, 1e-4                                  # forward-difference step in u (Henry factors: steep directions)
MAX_NFEV, DF_SAME = 150, 0.05                                # evaluations per local run; runs within DF_SAME of the best = same optimum
T_MAX = 8 * 60                                               # time budget of a local run [min]; then the last accepted iterate is kept
DF_END = 1.0                                                 # ends: end points within the rise of F by 1 (identify.py: dF = 1)
FTOL_R = 1e-5                                                # refine: relative tolerance on F
T_REF = float(os.environ.get("PROTOCOL_TREF", 100))          # refine: time budget [min] (Langmuir cases: 240)
CF = SETS["paper"]["cf"]
# case: objective, fixed fittings (V_in, V_out) [mL] (None: both free), Langmuir term, set of the previous estimate (refine start b)
CASES_P = dict(station=("J", (0.0, 1.0), False, "paper"), const=("Jc", (0.0, 1.0), False, "validation"),
               vout_0p5=("J", (0.0, 0.5), False, "vatt_0p5"), vout_2p0=("J", (0.0, 2.0), False, "vatt_2p0"), free=("J", None, False, "free"),
               langmuir=("J", (0.0, 1.0), True, "langmuir"), langmuir_const=("Jc", (0.0, 1.0), True, "langmuir_const"))
CASE = os.environ.get("PROTOCOL_CASE") or ("const" if os.environ.get("PROTOCOL_OBJ", "J") == "Jc" else "station")
OBJ, FIT, LANG, PREV = CASES_P[CASE]
CONST = OBJ == "Jc"                                          # Jc: constant-feed data only (the estimate of the model test)
TAG = {"station": "protocol", "const": "protocol_const"}.get(CASE, f"protocol_{CASE}")
FIXED = dict(VDN=FIT[0], VDO=FIT[1]) if FIT else {}          # V_in, V_out [mL]
BOUNDS = list(E.B_ALL) + ([] if FIT else list(E.B_FREE)) + (list(E.B_LANG) if LANG else []); NAMES = [n for n, _, _ in BOUNDS]; P = len(NAMES)
STEP = np.array([H_U_STEEP if n in ("aG", "aM") else H_U for n in NAMES])


def dic(u):
    d = {n: float(lo + (hi - lo) * np.clip(x, 0, 1)) for x, (n, lo, hi) in zip(u, BOUNDS)}
    if not LANG: d.update(E.LIN)
    d.update(FIXED); d["e3"] = -(d["e0"] + d["e1"] + d["e2"]); return d


vec = lambda d: np.array([(d[n] - lo) / (hi - lo) for n, lo, hi in BOUNDS])


def F_of(u):
    d = dic(u)
    if abs(d["e3"]) > E.E_MAX: return 1e5                    # porosity of column 4 outside the bounds of the others
    try: v = float(O.score(d, cf=CF, const=CONST)); return v if np.isfinite(v) else 1e5
    except Exception: return 1e5


def screen():
    from scipy.stats import qmc
    U = qmc.Sobol(P, scramble=True, seed=SEED_S).random(N_S); t0 = time.time()
    F = pool(F_of, list(U)); print(f"screening {N_S} points: {(time.time() - t0) / 60:.1f} min; F min {min(F):.2f}, median {np.median(F):.1f}", flush=True)
    wj(f"{TAG}_screen", dict(const=CONST, names=NAMES, n=N_S, seed=SEED_S, u=U.tolist(), F=[float(f) for f in F]))


def starts():
    s = rj(f"{TAG}_screen"); U, F = np.array(s["u"]), np.array(s["F"]); out = []
    for i in np.argsort(F):
        if F[i] >= 1e5: break
        if all(np.linalg.norm(U[i] - U[j]) / np.sqrt(P) >= D_MIN for j in out): out.append(int(i))
        if len(out) == K_LOC: break
    return [dict(src=f"screening point {i}", u=U[i].tolist(), F=float(F[i])) for i in out] + [dict(src="centre of the box", u=[.5] * P, F=float(F_of(np.full(P, .5))))]


def local(k, st=None, out=None, ftol=1e-8, t_max=T_MAX):
    from scipy.optimize import least_squares
    st = st or starts()[k]; u0 = np.array(st["u"]); t0 = time.time()
    _, MK = residuals(dic(u0), CF, const=CONST); nres = None; hist = []
    last = {}
    def fun(u):
        nonlocal nres
        if "u" in last and np.array_equal(last["u"], u): return last["r"]
        d = dic(u); pen = 30 * max(abs(d["e3"]) - E.E_MAX, 0) / .01      # porosity of column 4 beyond E_MAX: penalty residual
        try: r = np.concatenate([x for _, _, x in residuals(d, CF, MK, CONST)] + [[pen]])
        except Exception: r = None
        if r is None or not np.all(np.isfinite(r)):
            r = np.full(nres or 1, 1e3 / np.sqrt(nres or 1))                # failed simulation: large residual of the same length
        nres = nres or len(r); last.update(u=np.array(u, float), r=r); return r
    fun(u0)
    class Budget(Exception): pass
    acc = {}
    def jac(u):
        r = fun(u); acc.update(u=np.array(u, float), F=float(r @ r))
        if (time.time() - t0) / 60 > t_max: raise Budget
        J = np.empty((len(r), P))
        for j in range(P):
            h = STEP[j] if u[j] + STEP[j] <= 1 else -STEP[j]; v = u.copy(); v[j] += h; J[:, j] = (fun(v) - r) / h
        hist.append(dict(F=float(r @ r), minutes=(time.time() - t0) / 60)); print(f"start {k}: F {r @ r:.6f} at {(time.time() - t0) / 60:.0f} min", flush=True)
        return J
    try:
        res = least_squares(fun, u0, jac=jac, bounds=(0, 1), method="trf", x_scale="jac", ftol=ftol, xtol=1e-8, gtol=1e-8, max_nfev=MAX_NFEV)
    except Budget:
        res = type("R", (), dict(x=acc["u"], cost=acc["F"] / 2, status=-10, message=f"time budget of {t_max} min", nfev=-1, njev=len(hist)))()
    u = np.clip(res.x, 0, 1); Fend = float(O.score(dic(u), cf=CF, const=CONST))
    print(f"end start {k} ({st['src']}): F start {st['F']:.3f}, end {Fend:.6f}, status {res.status} ({res.message}), {res.nfev} evaluations, "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)
    wj(out or f"{TAG}_local_{k}", dict(case=CASE, const=CONST, k=k, start=st, u=u.tolist(), d=dic(u), F=Fend, F_ls=float(res.cost * 2), status=int(res.status), message=res.message,
                                   nfev=int(res.nfev), njev=int(res.njev or 0), history=hist, minutes=(time.time() - t0) / 60))


def collect():
    R = [rj(f"{TAG}_local_{k}") for k in range(K_LOC + 1)]; R = [r for r in R if r]
    best = min(R, key=lambda r: r["F"]); same = [r for r in R if r["F"] - best["F"] <= DF_SAME]
    U = np.array([r["u"] for r in same]); span = (U.max(0) - U.min(0)).tolist() if len(same) > 1 else [0.] * P
    ref = "validation" if CONST else "paper"                                                     # v1.1.0 estimate of the same data
    d_pkg = params(ref); u_pkg = vec(d_pkg); F_pkg = float(O.score(d_pkg, cf=CF, const=CONST))
    scr = rj(f"{TAG}_screen"); Fs = np.array(scr["F"]) if scr else np.array([np.nan])
    out = dict(names=NAMES, fixed=FIXED, N_S=N_S, seed=SEED_S, K_LOC=K_LOC, D_MIN=D_MIN, H_U=H_U, H_U_STEEP=H_U_STEEP, MAX_NFEV=MAX_NFEV, DF_SAME=DF_SAME,
               T_MAX=T_MAX, screen=dict(F_min=float(np.min(Fs)), F_median=float(np.median(Fs))),
               runs=[dict(k=r["k"], src=r["start"]["src"], F_start=r["start"]["F"], F=r["F"], status=r["status"], nfev=r["nfev"], minutes=r["minutes"],
                          njev=r.get("njev", len(r.get("history", []))), message=r.get("message", ""), u=r["u"],
                          dist_best=float(np.linalg.norm(np.array(r["u"]) - np.array(best["u"])) / np.sqrt(P))) for r in R],
               best=dict(k=best["k"], F=best["F"], d=best["d"], u=best["u"]), n_same=len(same), span_same=dict(zip(NAMES, span)),
               package_station=dict(F=F_pkg, dist_best=float(np.linalg.norm(u_pkg - np.array(best["u"])) / np.sqrt(P))))
    for r in sorted(out["runs"], key=lambda r: r["F"]): print(f"  start {r['k']:2d} {r['src']:22s} F {r['F_start']:10.2f} -> {r['F']:.4f}  status {r['status']}  "
                                                         f"distance to best {r['dist_best']:.3f}", flush=True)
    print(f"best F {best['F']:.6f}; {len(same)} of {len(R)} runs within {DF_SAME}; station model of the package F {F_pkg:.6f}, distance {out['package_station']['dist_best']:.3f}", flush=True)
    json.dump(out, open(os.path.join(EST, f"{TAG}.json"), "w", encoding="utf-8", newline="\n"), indent=1, default=float)


def ends():
    """predictions of the end points within DF_END of the best F: do the near-optimal end points describe the same unit?"""
    from identify import Z_PRED, _pred, pred10
    R = json.load(open(os.path.join(EST, f"{TAG}.json"), encoding="utf-8")); Fb = R["best"]["F"]
    near = sorted([r for r in R["runs"] if r["F"] - Fb <= DF_END], key=lambda r: r["F"])
    L = [(z, pr, dic(np.array(r["u"]))) for r in near for pr, zz in Z_PRED.items() for z in zz]; nz = sum(len(v) for v in Z_PRED.values())
    out = pool(_pred, L); rows = []
    for j, r in enumerate(near):
        d = dic(np.array(r["u"])); p10 = pred10(out[j * nz:(j + 1) * nz])
        rows.append(dict(k=r["k"], F=r["F"], dist_best=r["dist_best"], pred10=p10, gain10=p10["pulsed"] - p10["constant"],
                         KG=BASE["aG"] * d["aG"] + BASE["sG"] * d["sG"], KM=BASE["aM"] * d["aM"] + BASE["sM"] * d["sM"], d=d))
        print(f"  start {r['k']:2d} F {r['F']:.4f}: purity at 10 % recovery {p10['constant']:.2f} (constant), {p10['pulsed']:.2f} (partial feed)", flush=True)
    U = np.array([r["u"] for r in near]); span = dict(zip(NAMES, (U.max(0) - U.min(0)).tolist()))
    rng = lambda k: float(max(x[k] for x in rows) - min(x[k] for x in rows))
    o = dict(DF_END=DF_END, F_best=Fb, n_near=len(near), n_runs=len(R["runs"]), F_near_max=near[-1]["F"],
             F_other=sorted(r["F"] for r in R["runs"] if r["F"] - Fb > DF_END), span_u=span,
             span_rel={n: float((max(x["d"][n] for x in rows) - min(x["d"][n] for x in rows)) / abs(rows[0]["d"][n])) for n in NAMES if abs(rows[0]["d"][n]) > 1e-12},
             span_K_rel=dict(G=rng("KG") / rows[0]["KG"], M=rng("KM") / rows[0]["KM"]),
             span_sel=float(max(x["KM"] / x["KG"] for x in rows) - min(x["KM"] / x["KG"] for x in rows)),
             span_pred10=dict(constant=float(max(x["pred10"]["constant"] for x in rows) - min(x["pred10"]["constant"] for x in rows)),
                              pulsed=float(max(x["pred10"]["pulsed"] for x in rows) - min(x["pred10"]["pulsed"] for x in rows)), gain=rng("gain10")),
             rows=rows)
    print(f"{len(near)} of {len(R['runs'])} end points within {DF_END}: spread of the purity at 10 % recovery {o['span_pred10']}", flush=True)
    wj(f"{TAG}_ends", o)


def refine():
    """alternative formulation CASE by the local method from the lower-F of starts (a) and (b) (module docstring)"""
    base = json.load(open(os.path.join(EST, "protocol.json"), encoding="utf-8"))["best"]["d"]; prev = params(PREV)
    da = dict(base, **{n: prev[n] for n in NAMES if n not in base or n in ("sG", "sM", "qsat")})
    if not FIT: da.update(VDN=base["VDN"], VDO=base["VDO"])
    if LANG:                                                  # small Langmuir term (factors at their lower bound); K_H,i = a_i + s_i kept
        lo_s = {n: lo for n, lo, _ in E.B_LANG}; da["qsat"] = 1.0
        for i in ("G", "M"):
            K = BASE["a" + i] * base["a" + i] + BASE["s" + i] * base["s" + i]; da["s" + i] = lo_s["s" + i]
            da["a" + i] = (K - BASE["s" + i] * da["s" + i]) / BASE["a" + i]
    cand = []
    for src, d in (("station estimate", da), (f"previous set {PREV}", prev)):
        u = np.clip(vec(d), 0, 1); cand.append(dict(src=src, u=u.tolist(), F=float(F_of(u))))
    for c in cand: print(f"{CASE}: start {c['src']}: F {c['F']:.4f}", flush=True)
    st = min(cand, key=lambda c: c["F"]); st["candidates"] = [dict(src=c["src"], F=c["F"]) for c in cand]
    local(0, st=st, out=f"{TAG}_refine", ftol=FTOL_R, t_max=T_REF)


def register():
    """parameter sets of the paper from the protocol results (names as used by the scripts of the package)"""
    import shutil
    fn = os.path.join(EST, "parameter_sets.json"); shutil.copy(fn, os.path.join(EST, "parameter_sets_previous.json")); S = {}
    name_of = dict(station="paper", const="validation", vout_0p5="vatt_0p5", vout_2p0="vatt_2p0", free="free", langmuir="langmuir",
                   langmuir_const="langmuir_const")
    for case, (obj, fit, lang, prev) in CASES_P.items():
        if case in ("station", "const"):
            fp = os.path.join(EST, ("protocol" if case == "station" else "protocol_const") + ".json")
            if not os.path.exists(fp): print(f"{case}: no {fp}"); continue
            r = json.load(open(fp, encoding="utf-8"))["best"]; d, F, src = r["d"], r["F"], f"protocol.py {case}: best of {K_LOC + 1} local runs"
        else:
            r = rj(f"protocol_{case}_refine")
            if r is None: print(f"{case}: no results/protocol_{case}_refine.json"); continue
            d, F, src = r["d"], r["F"], f"protocol.py refine {case} (start: {r['start']['src']})"
        d = dict(d)
        if fit: d["sout"] = 1.0 if fit[0] + fit[1] > 0 else 0.5
        S[name_of[case]] = dict(src=src, objective=obj, cf=list(CF), VATT=(fit[0] + fit[1]) if fit else None,
                                fixed=dict(VDN=fit[0], VDO=fit[1]) if fit else {}, J=float(F), d=d, d_xpar=d)
        print(f"{name_of[case]:15s} {obj:2s} F {F:.6f}  ({src})", flush=True)
    json.dump(S, open(fn, "w", encoding="utf-8", newline="\n"), indent=1)
    refines()


def refines():
    """run summaries of the refined cases (results/ is not part of the package) -> estimates/protocol_refine.json"""
    R = {}
    for case in CASES_P:
        r = rj(f"protocol_{case}_refine")
        if r is not None: R[case] = {k: r[k] for k in ("case", "const", "start", "F", "status", "message", "nfev", "njev", "history", "minutes")}
    json.dump(R, open(os.path.join(EST, "protocol_refine.json"), "w", encoding="utf-8", newline="\n"), indent=1, default=float)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "screen": screen()
    elif w == "local": local(int(sys.argv[2]))
    elif w == "collect": collect()
    elif w == "ends": ends()
    elif w == "refine": refine()
    elif w == "register": register()
    elif w == "refines": refines()
