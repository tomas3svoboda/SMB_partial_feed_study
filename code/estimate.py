"""Parameter estimation (paper Section 3; SI sections "Feed composition and refit" and "Objective function at the estimate").
  check             objective of every parameter set of estimates/parameter_sets.json (J, or for the estimates without partial-feed
                    data its constant-feed part Jc), against the value stored with the set. A few minutes.
  fit <set>         the local estimation of a parameter set (paper, validation, vatt_0p5, vatt_2p0, free, langmuir, langmuir_const):
                    one isotherm for the four columns, one external porosity per column (e0..e2 free, e3 = -(e0 + e1 + e2), mean EPS).
                    Start: the v1.0.0 estimate of the set (estimates/parameter_sets_v1.json, column factors on the isotherm), converted by
                    porosity.map_set to the same retention volume of every column. CMA-ES in two stages, each restarted from the best
                    point so far. About 70 min with 11 processes.
  collect           estimates/parameter_sets.json from results/estimate_<set>.json of all sets, and estimates/estimation_runs.json
                    (the run summaries: start, bounds, generations; read by make_numbers.py).
  samples           for every parameter set: objective, its prior and data terms, model purity and total sugar of every HPLC sample.
The v1.0.0 global search, the V_att profile and the other runs of the SI took many hours; they are documented by their records in
estimates/records.json and are not repeated here.
python estimate.py check | fit <set> | collect | samples   (env NW processes)
  -> results/estimate_check.json, results/estimate_<set>.json, results/estimate_samples.json,
     estimates/parameter_sets.json, estimates/estimation_runs.json"""
import os, sys, time, json
import numpy as np
import objective as O
from common import SETS, EST, NW, params, wj, rj
from porosity import v1_sets, map_set

LIN = dict(sG=1e-9, sM=1e-9, qsat=1.0)                       # linear isotherm (Langmuir term removed)
E_MAX = .12                                                  # |porosity deviation| of a column from the mean porosity
B_ALL = [("VE", 0, 3), ("V23", 0, 2), ("VR", 0, 3), ("V1", 0, 5), ("V0", 0, 3), ("fV2", .1, 2.5), ("fV4", .1, 1.5), ("BoG", .2, 2.5), ("BoM", .2, 2.5),
         ("fII", .98, 1.01), ("fIV", .97, 1.03), ("fIV2", .98, 1.09), ("G", 4.3, 5.0), ("e0", -E_MAX, E_MAX), ("e1", -E_MAX, E_MAX), ("e2", -E_MAX, E_MAX),
         ("aG", .4, 1.4), ("aM", .4, 1.4), ("Vt", .1, 1.5), ("Vm", .02, 1.0)]
B_SPLIT = [("sout", 0.0, 1.0)]                               # V_in + V_out fixed: split s_out = V_out / (V_in + V_out)
B_FREE = [("VDO", 0, 3), ("VDN", 0, 3)]                      # V_in and V_out free
B_LANG = [("sG", .1, 2.0), ("sM", .1, 2.0), ("qsat", .4, 2.5)]   # lower bound of s_i 0.15 in v1.0.0
# set: V_in + V_out [mL] (None: free), Langmuir term, CMA-ES seed, clip of the start vector; objective and feed: those of the v1.0.0 set
CASES = dict(paper=(1.0, False, 29, .005), validation=(1.0, False, 31, .02), vatt_0p5=(0.5, False, 37, .005), vatt_2p0=(2.0, False, 41, .005),
             free=(None, False, 43, .005), langmuir=(None, True, 47, .005), langmuir_const=(None, True, 53, .005))
STAGES = ((.005, 60), (.003, 40))                            # initial step : generations
CASE = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "fit" else "paper"
VATT, LANG, SEED, CLIP = CASES[CASE]
S1 = v1_sets()[CASE]; CF, CONST = list(S1["cf"]), S1["objective"] == "Jc"
BOUNDS = B_ALL + (B_SPLIT if VATT else B_FREE) + (B_LANG if LANG else [])
STDS = [{"aG": .1, "aM": .1, "BoG": .3, "BoM": .3}.get(n, 1.) for n, _, _ in BOUNDS]   # the objective is ~100x steeper in aG / aM

vec = lambda d: np.array([(d[n] - lo) / (hi - lo) for n, lo, hi in BOUNDS])
def dic(u):
    d = {n: float(lo + (hi - lo) * np.clip(x, 0, 1)) for x, (n, lo, hi) in zip(u, BOUNDS)}
    if not LANG: d.update(LIN)
    if VATT: d["VDO"] = VATT * d["sout"]; d["VDN"] = VATT * (1 - d["sout"])
    d["e3"] = -(d["e0"] + d["e1"] + d["e2"]); return d


def ev(u):
    d = dic(u)
    if abs(d["e3"]) > E_MAX: return 1e5
    try: v = float(O.score(d, cf=CF, const=CONST)); return v if np.isfinite(v) else 1e5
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
    d0, info = map_set(S1["d"])
    if VATT: d0["sout"] = d0["VDO"] / VATT
    u0 = vec(d0); out = [f"{n} {d0[n]:.4g}" for (n, lo, hi), x in zip(BOUNDS, u0) if not 0 <= x <= 1]
    J0 = ev(u0); J0c = ev(u0.clip(CLIP, 1 - CLIP))
    print(f"fit {CASE} ({'Jc' if CONST else 'J'}, feed {CF[1]:.2f}, V_att {VATT}, Langmuir {LANG}): v1.0.0 {S1['J']:.6f}, "
          f"converted start {J0:.6f}, clipped {J0c:.6f}; outside the bounds: {out or 'none'}; eps {np.round(info['eps'], 4)}", flush=True)
    best = (J0c, dic(u0.clip(CLIP, 1 - CLIP))); t0 = time.time(); log = []; k_all = 0
    with ProcessPoolExecutor(NW) as ex:
        for sig, gmax in STAGES:
            es = cma.CMAEvolutionStrategy(vec(best[1]).clip(CLIP, 1 - CLIP), sig, dict(popsize=22, seed=SEED, verbose=-9, bounds=[0, 1], CMA_stds=STDS))
            for k in range(gmax):
                if es.stop(): break
                U = es.ask(); F = list(ex.map(ev, U)); es.tell(U, F); i = int(np.argmin(F)); k_all += 1
                if F[i] < best[0]: best = (F[i], dic(U[i]))
                print(f"{CASE} stage sigma {sig} gen {k + 1} {(time.time() - t0) / 60:.1f} min {'Jc' if CONST else 'J'} {best[0]:.6f} sigma {es.sigma:.4f}", flush=True)
            log.append(dict(sigma0=sig, generations=k + 1, J=best[0]))
    x = best[1]; eps = [O.Mo.EPS + x[f"e{i}"] for i in range(4)]
    print(f"end {CASE} {best[0]:.6f} after {k_all} generations ({(time.time() - t0) / 60:.0f} min); eps (e0..e3) {np.round(eps, 4)}", flush=True)
    wj(f"estimate_{CASE}", dict(case=CASE, version="1.1.0", objective="Jc" if CONST else "J", cf=CF, VATT=VATT, langmuir=LANG, J=best[0], x=x,
                                start=dict(src=S1["src"], J_v1=S1["J"], J=J0, J_clipped=J0c, x=d0, outside=out, mapping=info),
                                bounds=BOUNDS, stages=log, generations=k_all, seed=SEED, minutes=(time.time() - t0) / 60))


def collect():
    S, R = {}, {}
    for name, (vatt, lang, _, _) in CASES.items():
        r = rj(f"estimate_{name}"); s1 = v1_sets()[name]
        if r is None: print(f"{name}: no results/estimate_{name}.json"); continue
        R[name] = r
        S[name] = dict(src=f"estimate.py fit {name} (start: v1.0.0 {s1['src'].split(' ')[0]}, converted by porosity.py)", objective=r["objective"],
                       cf=r["cf"], VATT=vatt, J=r["J"], d=r["x"], d_xpar=r["x"])
        print(f"{name:15s} {r['objective']:2s} v1.0.0 {s1['J']:.4f} -> start {r['start']['J']:.4f} -> {r['J']:.4f}", flush=True)
    json.dump(S, open(os.path.join(EST, "parameter_sets.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    json.dump(R, open(os.path.join(EST, "estimation_runs.json"), "w", encoding="utf-8", newline="\n"), indent=1)   # read by make_numbers.py


def _samples_one(name):
    s = SETS[name]; d = params(name); r = O.score(d, True, cf=s["cf"], const=s["objective"] == "Jc"); HP = O.DAT["HP"]
    meas = {n: v for blk in ("j2", "j3", "j5", "test") for n, v in HP[blk].items()}
    mod = {n: v for src in (r["H2"], r["N3"], r["M"]) for n, v in src.items()}
    prior = float(sum(r["prior"].values()))                    # weak prior of the estimate (with the fixed Langmuir factors of linear sets)
    smp = {n: dict(model=O.pu(np.asarray(mod[n])), model_tot=float(np.sum(mod[n])), meas=O.pu(np.asarray(meas[n])), meas_tot=float(np.sum(meas[n])))
           for n in meas if n in mod}
    return name, dict(objective=s["objective"], cf=s["cf"], J=float(r["J"]), Jc=r.get("Jc"), prior=prior, samples=smp)


def samples():
    from common import pool
    wj("estimate_samples", dict(pool(_samples_one, list(SETS), nw=min(NW, len(SETS)))))


if __name__ == "__main__":
    {"check": check, "fit": fit, "collect": collect, "samples": samples}[sys.argv[1]]()
