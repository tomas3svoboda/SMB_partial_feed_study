"""v1.1.0: column inequality carried by the external porosity of each column instead of a factor on the isotherm.

The v1.0.0 sets (estimates/parameter_sets_v1.json) have one porosity EPS, a bed length of 305 mm and column factors c_i: the
isotherm of column j is R_j times that of the mean column. The v1.1.0 model has one isotherm for all columns (the resin is the same),
a porosity eps_j per column (the packing differs) and the measured mean bed height, L = 313 mm. map_set() converts a v1.0.0 set into
the start of its v1.1.0 estimate: for every column and sugar, the retention volume of the bed, V_c [eps + (1 - eps) K], is kept;
the mean porosity stays EPS, K_i follows from the mean retention of sugar i, and eps_j from the retention of column j (mean of the
two sugars). The isotherm factors (a_i, s_i) are scaled so that the mean column has K_i; qsat with the mean of the two scale factors.
The initial state of the plant history (model.warm_state) is simulated with the bed length of v1.1.0; with the v1.0.0 parameters
this alone changes the objective (column "now").
python porosity.py  -> results/porosity_map.json: objective of every v1.0.0 set (stored, now) and of its converted start"""
import json, os
import numpy as np
import model as Mo
from common import BASE, REAL, EST, wj


def v1_sets():
    return json.load(open(os.path.join(EST, "parameter_sets_v1.json"), encoding="utf-8"))


def map_set(d):
    """v1.0.0 factors d (column factors c_i) -> v1.1.0 factors (porosity deviations e_i), same retention volume of every column"""
    cols = Mo.columns(Mo.physical(d, BASE, REAL))
    K = np.array([c.lam + c.H for c in cols])                      # (column j, sugar i): slope of the isotherm at low concentration
    eps0, s = Mo.EPS, Mo.L_COL / Mo.L_COL_V1
    T = eps0 + (1 - eps0) * K                                      # retention per bed volume of v1.0.0
    Kn = (T.mean(axis=0) / s - eps0) / (1 - eps0)                  # isotherm of the mean column at L = 313 mm
    ej = ((T / s - Kn) / (1 - Kn)).mean(axis=1) - eps0             # porosity deviation of model column j
    perm = list(BASE["RPERM"]); e = np.zeros(4)
    for j in range(4): e[perm[j]] = ej[j]
    e -= e.mean()                                                  # mean porosity EPS
    Rbar = np.mean([np.asarray(Mo.physical(d, BASE, REAL)["Vs"])[perm[j]] for j in range(4)])
    g = Kn / (K.mean(axis=0) / Rbar)                               # scale of the isotherm factors (R_j -> 1)
    dn = {k: v for k, v in d.items() if k not in ("c0", "c1", "c2", "c3")}
    dn["aG"] = d["aG"] * g[0]; dn["aM"] = d["aM"] * g[1]
    if d.get("sG", 0) > 1e-6: dn["sG"] = d["sG"] * g[0]; dn["sM"] = d["sM"] * g[1]; dn["qsat"] = d["qsat"] * float(np.mean(g))
    for i in range(4): dn[f"e{i}"] = float(e[i])
    return dn, dict(K_v1=K.mean(axis=0).tolist(), K=Kn.tolist(), eps=[eps0 + e[perm[j]] for j in range(4)], r=(K.mean(axis=1) / K.mean()).tolist())


def _one(name):
    import objective as O
    s = v1_sets()[name]; dn, info = map_set(s["d"]); const = s["objective"] == "Jc"
    j1 = O.score(s["d"], cf=s["cf"], const=const); j2 = O.score(dn, cf=s["cf"], const=const)
    return name, dict(objective=s["objective"], cf=s["cf"], stored=s["J"], now=j1, converted=j2, x=dn, **info)


if __name__ == "__main__":
    from common import pool
    R = dict(pool(_one, list(v1_sets()), nw=7))
    for name, r in R.items():
        print(f"{name:15s} v1.0.0 stored {r['stored']:.4f} now {r['now']:.4f} | converted {r['converted']:.4f} | eps {np.round(r['eps'], 3)} K {np.round(r['K'], 4)}", flush=True)
    wj("porosity_map", R)
