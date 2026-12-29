"""Paths, base model, parameter sets and small helpers shared by the scripts of the package."""
import os, json
import datetime as dt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA, EST, RES, OUT = (os.path.join(ROOT, n) for n in ("data", "estimates", "results", "output"))
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
for _d in (RES, FIG, TAB): os.makedirs(_d, exist_ok=True)
NW = int(os.environ.get("NW", max(1, (os.cpu_count() or 2) - 1)))       # worker processes

BASE = json.load(open(os.path.join(DATA, "model", "base_params.json")))  # base model (factors of the estimates apply to it)
REAL = [BASE["Vs"][i] for i in (2, 1, 0, 3)]                             # column volumes of the four model columns (2025 pulses)
SETS = json.load(open(os.path.join(EST, "parameter_sets.json")))        # paper model and the alternative estimates
REC = json.load(open(os.path.join(EST, "records.json")))                # summaries of the estimation runs
PAPER_CF = SETS["paper"]["cf"]                                           # feed of the plant history in the paper model's fit [g/L]


def params(name="paper", xpar=False):
    """parameter dict (factors on the base model, extra-column volumes, RI response, vial transport) of an estimate;
    xpar: the set as used for the cost of the extra-column volume (paper model overlaid with the estimate)"""
    return dict(SETS[name]["d_xpar" if xpar else "d"])


def rj(name):
    fn = os.path.join(RES, name + ".json"); return json.load(open(fn)) if os.path.exists(fn) else None


def wj(name, obj):
    json.dump(obj, open(os.path.join(RES, name + ".json"), "w"), indent=1, default=float)


# plant clock: Central European Time (UTC+1, no daylight saving in December), independent of the machine's time zone
CET = dt.timezone(dt.timedelta(hours=1))
def ts(s):
    """plant clock 'YYYY-MM-DDTHH:MM:SS[.ffffff]' (CET) -> epoch seconds (whole seconds + microseconds / 1e6)"""
    x = dt.datetime.fromisoformat(s); return x.replace(microsecond=0, tzinfo=CET).timestamp() + x.microsecond / 1e6
def clock(v):
    """epoch seconds -> naive plant-clock datetime"""
    return dt.datetime.fromtimestamp(v, CET).replace(tzinfo=None)


def pool(fn, L, nw=None, initializer=None, initargs=()):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(nw or NW, initializer=initializer, initargs=initargs) as ex: return list(ex.map(fn, L))


def at_rec(rows, R):
    """purity at recovery R by linear interpolation along a scan (rows with 'rec', 'pur')"""
    rr = sorted(rows, key=lambda r: r["rec"]); x = np.array([r["rec"] for r in rr]); y = np.array([r["pur"] for r in rr])
    if len(x) < 2 or R < x.min() or R > x.max(): return float("nan")
    return float(np.interp(R, x, y))


def curves(R, keys=("tag", "prof")):
    out = {}
    for r in R: out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return {" | ".join(map(str, k)): {f"{R0}": at_rec(v, R0) for R0 in (5, 10, 20)} for k, v in out.items()}
