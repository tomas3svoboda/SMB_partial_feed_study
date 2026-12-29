"""Plant RI signals of the whole campaign (1 Hz) on the plant clock, and per switching period the mean of the extract and raffinate
RI above the period minimum (the baseline drift is removed per period, as in the fit) -> results/longrun.npz (long-run figure, SI).
Plant clock of a run = t_run + median(plant time - t_run) over its valve switches. python longrun.py"""
import os, csv
import numpy as np
from common import DATA, RES, ts


def rows(name):
    with open(os.path.join(DATA, "plant", name), newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def main():
    ri, sw = rows("ri_campaign.csv"), rows("switches.csv"); runs = list(dict.fromkeys(r["run"] for r in ri))
    T, E, R, SW, PER = [], [], [], [], []
    for n in runs:
        S = [(ts(r["plant_time"]), float(r["t_run_s"]), int(r["valve"])) for r in sw if r["run"] == n]
        off = np.median([a - b for a, b, _ in S])
        X = np.array([[float(r["t_run_s"]), float(r["RI_E_nRIU"]), float(r["RI_R_nRIU"])] for r in ri if r["run"] == n])
        t, e, f = X[:, 0] + off, X[:, 1] / 1000., X[:, 2] / 1000.; s = np.array([[b + off, v] for _, b, v in S])
        T.append(t); E.append(e); R.append(f); SW.append(s)
        for a, b, v in zip(s[:-1, 0], s[1:, 0], s[:-1, 1]):
            i = (t >= a + 8) & (t < b - 8)
            if i.sum() < 300 or b - a > 1500: continue                     # incomplete periods and gaps
            PER.append((a, b, v, np.nanmean(e[i] - np.nanmin(e[i])), np.nanmean(f[i] - np.nanmin(f[i])), np.nanmin(e[i]), np.nanmin(f[i])))
    np.savez_compressed(os.path.join(RES, "longrun.npz"), t=np.concatenate(T), ext=np.concatenate(E), raf=np.concatenate(R), sw=np.concatenate(SW), per=np.array(PER))
    print("longrun:", len(runs), "runs,", sum(map(len, T)), "s,", len(PER), "periods")


if __name__ == "__main__": main()
