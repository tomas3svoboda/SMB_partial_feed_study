"""Parameters of the estimates and their objective (paper Section 3; SI sections "Objective function and prior", "Estimation protocol").
The parameters, their bounds and the linear isotherm are defined here; the estimates themselves come from protocol.py.
  check             objective of every parameter set of estimates/parameter_sets.json (F, or for the estimates without partial-feed
                    data its constant-feed part F_c), against the value stored with the set. A few minutes.
  samples           for every parameter set: objective, its prior and data terms, model purity and total sugar of every HPLC sample.
python estimate.py check | samples   (env NW processes)  -> results/estimate_check.json, results/estimate_samples.json"""
import sys
import numpy as np
import objective as O
from common import SETS, NW, params, wj

LIN = dict(sG=1e-9, sM=1e-9, qsat=1.0)                       # linear isotherm (Langmuir term removed)
E_MAX = .12                                                  # |porosity deviation| of a column from the mean porosity
# the 20 parameters of the station model (V_in, V_out fixed) with their bounds
B_ALL = [("VE", 0, 3), ("V23", 0, 2), ("VR", 0, 3), ("V1", 0, 5), ("V0", 0, 3), ("fV2", .1, 2.5), ("fV4", .1, 1.5), ("BoG", .2, 2.5), ("BoM", .2, 2.5),
         ("fII", .98, 1.01), ("fIV", .97, 1.03), ("fIV2", .98, 1.09), ("G", 4.3, 5.0), ("e0", -E_MAX, E_MAX), ("e1", -E_MAX, E_MAX), ("e2", -E_MAX, E_MAX),
         ("aG", .4, 1.4), ("aM", .4, 1.4), ("Vt", .1, 1.5), ("Vm", .02, 1.0)]
B_SPLIT = [("sout", 0.0, 1.0)]                               # V_in + V_out fixed, split s_out = V_out / (V_in + V_out) estimated
B_FREE = [("VDO", 0, 3), ("VDN", 0, 3)]                      # V_in and V_out estimated
B_LANG = [("sG", .1, 2.0), ("sM", .1, 2.0), ("qsat", .4, 2.5)]   # modified Langmuir isotherm: factors on H_i and q_s


def check():
    res = {}
    for name, s in SETS.items():
        v = O.score(params(name), cf=s["cf"], const=s["objective"] == "Jc")
        res[name] = dict(objective=s["objective"], cf=s["cf"], stored=s["J"], now=v, diff=v - s["J"])
        print(f"{name:15s} {s['objective']:2s} (feed {s['cf'][1]:.2f}): stored {s['J']:.6f}, now {v:.6f}, difference {v - s['J']:+.1e}", flush=True)
    wj("estimate_check", res)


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
    {"check": check, "samples": samples}[sys.argv[1]]()
