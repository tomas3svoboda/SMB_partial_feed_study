"""Reproduce every model number, table and figure of the paper from the curated data (data/) and the parameter estimates
(estimates/). About 100 min on 12 cores. Writes results/ (intermediate results) and output/ (numbers.tex, tables, figures),
then compares output/ with the checksums of the version used in the paper (output/SHA256SUMS).
python run_all.py [--check-estimates]   (env NW: worker processes, default: number of cores - 1)"""
import os, sys, time, hashlib, subprocess

ROOT = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(ROOT, "code"); PY = sys.executable
# compile the numba kernels once, in a process of their own: later processes load them from the cache (code/__pycache__).
# A kernel compiled in the process that uses it can differ from the cached one in the last digits (fastmath).
WARM = ("import model as Mo, pulses as P; from common import BASE, REAL, params; Mo.warm_state(BASE, REAL, n=1); "
        "P.run_pulse(P.column(params(), 1), 1.0, .1, tmax=1.)")
STEPS = [("compile the kernels", ["-c", WARM]),
         ("single-column pulses of 2025: porosity of each column (stage 1, checked against the prior)", ["pulses.py", "stage1"]),
         ("single-column pulses of 2025: pulse path, Bo per column", ["pulses.py", "check"]),
         ("physical constants of every parameter set", ["pulses.py", "phys"]),
         ("objective and HPLC samples of every parameter set", ["estimate.py", "samples"]),
         ("estimation protocol: predictions at the end points near the best (station model)", ["protocol.py", "ends"]),
         ("estimation protocol: predictions at the end points near the best (constant-feed data)", ["protocol.py", "ends"], dict(PROTOCOL_OBJ="Jc")),
         ("identifiability of the station model", ["identify.py", "paper"]), ("identifiability with the fittings estimated", ["identify.py", "free"])]
STEPS += [(f"station model: {c}", ["station.py", c]) for c in ("single", "B", "C", "C2", "E", "D", "V0", "grid", "phase", "batch", "eqads", "reopt")]
STEPS += [(f"station model: other estimate {s}", ["station.py", "xpar", s]) for s in ("langmuir", "langmuir_const", "validation", "vatt_0p5", "vatt_2p0", "free")]
STEPS += [("station model: validation estimate (zone II scan)", ["station.py", "B", "validation"]),
          ("station model: fittings estimated, extra-column volumes removed", ["station.py", "V0", "free"]),
          ("station model: fittings estimated, selectivity and plates", ["station.py", "E", "free"])]
STEPS += [("station model: four columns in series for every estimate", ["station.py", "xbatch"])]
STEPS += [("station model: flow rates and switching time scaled together", ["station.py", "scale"])]
STEPS += [("station model: local equilibrium (LDF rate constant x 10 and x 100)", ["station.py", "km"])]
STEPS += [(f"further simulations: {lab}", ["further.py", c]) for c, lab in (("tmb", "8 to 32 columns (approach to the true moving bed)"),
          ("pew", "partial extract withdrawal and partial discard"), ("hu", "plate height proportional to the velocity"))]
STEPS += [(f"plant history: {c}", ["plant.py", c]) for c in ("fig_data", "css", "settle", "outage", "profiles", "history")]
STEPS += [("plant RI of the campaign", ["longrun.py"]), ("HPLC evaluation", ["hplc.py"]), ("extract RI response", ["ri_gain.py"]),
          ("HPLC analysed after the campaign", ["weekend.py"]), ("figures", ["figs_paper.py"]), ("long-run figure", ["fig_longrun.py"]),
          ("graphical abstract", ["fig_graphical_abstract.py"]), ("numbers and tables", ["make_numbers.py"])]
if "--check-estimates" in sys.argv: STEPS.append(("objective of every parameter set", ["estimate.py", "check"]))


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    for i, (lab, args, *env) in enumerate(STEPS, 1):
        t1 = time.time(); print(f"[{i}/{len(STEPS)}] {lab} ...", flush=True)
        r = subprocess.run([PY] + args, cwd=CODE, env=dict(os.environ, **(env[0] if env else {})))
        if r.returncode: sys.exit(f"step failed: {' '.join(args)}")
        print(f"      {(time.time() - t1) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.0f} min")
    ref = os.path.join(ROOT, "output", "SHA256SUMS")
    if os.path.exists(ref):
        same, diff = [], []
        for l in open(ref, encoding="utf-8"):
            h, f = l.split(maxsplit=1); f = f.strip()
            (same if os.path.exists(os.path.join(ROOT, f)) and sha(os.path.join(ROOT, f)) == h else diff).append(f)
        print(f"outputs identical to the version used in the paper: {len(same)} of {len(same) + len(diff)}")
        for f in diff: print("   differs:", f)
        if diff: print("   (figures depend on the installed fonts and matplotlib version; numbers and tables on the numerical libraries)")


if __name__ == "__main__": main()
