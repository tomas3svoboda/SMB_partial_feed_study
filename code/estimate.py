"""Parameter estimation (paper Section 3; SI sections "Feed composition and refit" and "Objective function at the estimate").
  check             objective of every parameter set of estimates/parameter_sets.json (J, or for the estimates without partial-feed
                    data its constant-feed part Jc), against the value stored with the set. A few minutes.
  fit paper         the final local estimation of the paper model: measured feed 5.98/9.03 g/L, V_in + V_out fixed at 1.0 mL (split
                    s_out = V_out / (V_in + V_out) free), linear isotherm; CMA-ES in two stages from the stored start (the 1.0 mL point of
                    the V_att profile, estimated with feed 5.98/8.80 g/L), each stage restarted from the best point so far. About 70 min
                    with 11 processes. With the same package versions it repeats the stored run and ends at the paper model.
  fit validation    the same for the validation estimate (objective: the constant-feed part Jc only).
The global search, the V_att profile and the other runs of the SI took many hours; they are documented by their records in
estimates/records.json and are not repeated here.
python estimate.py check | fit paper|validation   (env NW processes)   -> results/estimate_check.json, results/estimate_<case>.json"""
import os, sys, time
import numpy as np
import objective as O
from common import SETS, REC, NW, params, wj

FIX = dict(sG=1e-9, sM=1e-9, qsat=1.0)                       # linear isotherm (Langmuir term removed)
BOUNDS = [("VE", 0, 3), ("V23", 0, 2), ("VR", 0, 3), ("V1", 0, 5), ("V0", 0, 3), ("fV2", .1, 2.5), ("fV4", .1, 1.5), ("BoG", .2, 2.5), ("BoM", .2, 2.5),
          ("fII", .98, 1.01), ("fIV", .97, 1.03), ("fIV2", .98, 1.09), ("G", 4.3, 5.0), ("c0", .92, 1.08), ("c1", .92, 1.08), ("c2", .92, 1.08), ("c3", .92, 1.08),
          ("aG", .4, 1.4), ("aM", .4, 1.4), ("Vt", .1, 1.5), ("Vm", .02, 1.0), ("sout", 0.0, 1.0)]
STDS = [{"aG": .1, "aM": .1, "BoG": .3, "BoM": .3}.get(n, 1.) for n, _, _ in BOUNDS]   # the objective is ~100x steeper in aG / aM
# case: record of the run, objective, V_in + V_out [mL], stages (initial step : generations), seed, clip of the start vector
CASES = dict(paper=("joint5rv_feed", False, 1.0, ((.005, 60), (.003, 40)), 29, .005),
             validation=("joint5x_constlinvf", True, 1.0, ((.005, 60), (.003, 40)), 31, .02))
CASE = sys.argv[2] if len(sys.argv) > 2 else "paper"
REC_, CONST, VATT, STAGES, SEED, CLIP = CASES[CASE]

vec = lambda d: np.array([(d[n] - lo) / (hi - lo) for n, lo, hi in BOUNDS])
def dic(u):
    d = dict({n: float(lo + (hi - lo) * np.clip(x, 0, 1)) for x, (n, lo, hi) in zip(u, BOUNDS)}, **FIX)
    d["VDO"] = VATT * d["sout"]; d["VDN"] = VATT * (1 - d["sout"]); return d


def ev(u):
    try: v = float(O.score(dic(u), const=CONST)); return v if np.isfinite(v) else 1e5
    except Exception: return 1e5


def check():
    res = {}
    for name, s in SETS.items():
        v = O.score(params(name), cf=s["cf"], const=s["objective"] == "Jc")
        res[name] = dict(objective=s["objective"], cf=s["cf"], stored=s["J"], now=v, diff=v - s["J"])
        print(f"{name:15s} {s['objective']:2s} (feed {s['cf'][1]:.2f}): stored {s['J']:.6f}, now {v:.6f}, difference {v - s['J']:+.1e}", flush=True)
    wj("estimate_check", res)


def fit():
    import cma
    from concurrent.futures import ProcessPoolExecutor
    R = REC[REC_]; d0 = R["start"]["x"]; J0 = R["start"]["Jc" if CONST else "J"]
    print(f"fit {CASE}: start {J0:.6f} (stored), now {ev(vec(d0)):.6f}", flush=True)
    best = (J0, d0); t0 = time.time(); log = []; k_all = 0
    with ProcessPoolExecutor(NW) as ex:
        for sig, gmax in STAGES:
            es = cma.CMAEvolutionStrategy(vec(best[1]).clip(CLIP, 1 - CLIP), sig, dict(popsize=22, seed=SEED, verbose=-9, bounds=[0, 1], CMA_stds=STDS))
            for k in range(gmax):
                if es.stop(): break
                U = es.ask(); F = list(ex.map(ev, U)); es.tell(U, F); i = int(np.argmin(F)); k_all += 1
                if F[i] < best[0]: best = (F[i], dic(U[i]))
                print(f"stage sigma {sig} gen {k + 1} {(time.time() - t0) / 60:.1f} min {'Jc' if CONST else 'J'} {best[0]:.6f} sigma {es.sigma:.4f}", flush=True)
            log.append(dict(sigma0=sig, generations=k + 1, J=best[0]))
    ref = REC[REC_]["best"]["x"]; dx = max(abs(best[1][n] - ref[n]) for n in ref)
    print(f"end {best[0]:.12f} after {k_all} generations; stored run {REC[REC_]['best']['Jc' if CONST else 'J']:.12f}; max |x - stored x| {dx:.1e}", flush=True)
    wj(f"estimate_{CASE}", dict(case=CASE, objective="Jc" if CONST else "J", J=best[0], x=best[1], stages=log, generations=k_all,
                                stored_J=REC[REC_]["best"]["Jc" if CONST else "J"], max_dx=dx, minutes=(time.time() - t0) / 60))


if __name__ == "__main__":
    {"check": check, "fit": fit}[sys.argv[1]]()
