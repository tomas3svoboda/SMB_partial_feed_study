"""HPLC evaluation (SI section "HPLC chromatograms"). Measured data only, independent of the SMB model. Method used for every HPLC number of the paper:
window 19.5-25.5 min with a straight baseline through its first and last 0.6 min; templates = the 1 g/L galactose and mannose
standards of day 1 (per g/L); common shift and common stretch about each template's maximum ("scale"), plus a straight line;
concentrations by linear least squares. Reads the representative chromatograms of data/hplc/chromatograms (RI in nRIU, 5 Hz).
Also checks the whole runs (35 min) for peaks outside the sugar window that are not in the standards or the feed.
Outputs: output/figures/figS_hplc.pdf/png, figS_hplc_full.pdf/png, output/tables/tab_hplc_checks.tex, results/hplc_checks.json.
python hplc.py"""
import os, json
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from common import DATA, RES, TAB
from style import plt, MM, W2, GAL, MAN, GREY, plabel, save

W, FL = (19.5, 25.5), .6                                               # evaluation window [min], baseline ends [min]
tu = np.arange(19.5, 25.5, .005)                                       # template grid [min]


def read(key):
    """raw chromatogram: time [min], RI [uRIU]; sampling period 0.2 s as stored by the data system (float32)"""
    y = np.loadtxt(os.path.join(DATA, "hplc", "chromatograms", key + ".csv"), delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    return np.arange(len(y)) * float(np.float32(0.2)) / 60.0, y.astype(float) / 1000.0


def load(key):
    """window with a straight baseline through its first and last 0.6 min removed"""
    t, y = read(key); k = (t >= W[0]) & (t <= W[1]); t, y = t[k], y[k]
    e = (t < W[0] + FL) | (t > W[1] - FL); return t, y - np.polyval(np.polyfit(t[e], y[e], 1), t)


def broad(T, a):
    """template T stretched by the factor a about its maximum (area kept)"""
    g = np.interp(tu, *T, left=0, right=0); c = tu[g.argmax()]; return np.interp((tu - c) / a + c, tu, g, left=0, right=0) / a


def fitb(t, y, TG, TM):
    """y = Gal TG + Man TM (common shift p0, common stretch p1) + a + b (t - mean t); multi-start least squares"""
    def X(p):
        c = [np.interp(t - p[0], tu, broad(TG, p[1])), np.interp(t - p[0], tu, broad(TM, p[1]))]
        return np.c_[np.array(c).T, np.ones_like(t), t - t.mean()]
    def r(p): A = X(p); return A @ np.linalg.lstsq(A, y, rcond=None)[0] - y
    b = None
    for s in (-.15, 0, .1):
        for a in (1., 1.1):
            q = least_squares(r, [s, a], x_scale=[.05, .05], diff_step=1e-2, bounds=([-1, .5], [1, 2]))
            if b is None or q.cost < b.cost: b = q
    A = X(b.x); c = np.linalg.lstsq(A, y, rcond=None)[0]; return c, b.x, np.sqrt(np.mean(b.fun ** 2)), b.fun, A


GT, MT = load("tmpl_Gal_1gL_15Dec"), load("tmpl_Man_1gL_15Dec")


def bad(key):
    """injection of air: early spike and a dip after the sugar peaks"""
    ta, ya = read(key)
    dip = ya[(ta > 25.8) & (ta < 29)].min() - np.median(ya[(ta > 24.6) & (ta < 25.2)]); early = ya[(ta > .4) & (ta < 1.2)].max() - np.median(ya[(ta > 1.5) & (ta < 2.5)])
    return bool(early > .25 and dip < -3)


def ev(t, y):
    q, p, r, e, A = fitb(t, y, GT, MT); s = q[0] + q[1]
    return dict(gal=float(q[0]), man=float(q[1]), sum=float(s), pur=float(100 * q[1] / s), rms=float(r), shift=float(p[0]), stretch=float(p[1]), A=A, q=q, res=e)


def evf(key):
    t, y = load(key); r = ev(t, y); r["bad"] = bad(key); r["t"], r["y"] = t, y; return r


FULL = (8.0, 19.5, 27.8, 34.0)                                         # full-run check: 8-19.5 and 27.8-34 min (after the injection region, the sugar peaks and the system peak)


def full(key):
    """whole run (35 min) after removing a 4-min running median: peaks outside the sugar window above 5 x noise (and 0.05 uRIU),
    in % of the sugar peak; any isomerisation or degradation product separated from galactose and mannose would appear here"""
    t, y = read(key); z = y - median_filter(y, size=int(round(4 / (t[1] - t[0]))) | 1, mode="nearest")
    pk = (y[(t >= W[0]) & (t <= W[1])] - np.median(y[(t > W[0] - 1) & (t < W[0] - .1)])).max()
    m = (t > FULL[0]) & ((t < FULL[1]) | (t > FULL[2])) & (t < FULL[3]); s = 1.4826 * np.median(np.abs(z[m] - np.median(z[m])))
    i, _ = find_peaks(np.where(m, z, 0), height=max(5 * s, .05), distance=int(.3 / (t[1] - t[0])))
    return t, z, pk, [(float(t[j]), float(100 * z[j] / pk)) for j in i]


def fullcheck():
    """standards, mixtures and feed give the reference positions; every extract and raffinate injection is checked against them"""
    keys = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "hplc", "chromatograms")))
    ref = [k for k in keys if any(s in k for s in ("tmpl_", "Gal_1g", "Man_1g", "Mix75", "mix_", "Feed"))]
    smp = [k for k in keys if k not in ref and not bad(k)]
    P = {k: full(k)[3] for k in ref + smp}; pos = [p[0] for k in ref for p in P[k]]
    new = {k: [p for p in P[k] if min(abs(p[0] - r) for r in pos) > .6] for k in smp}
    return dict(window=FULL, n_ref=len(ref), n_samples=len(smp), ref_max=max(p[1] for k in ref for p in P[k]),
                std_max=max(p[1] for k in ref if "Feed" not in k for p in P[k]), smp_max=max([p[1] for k in smp for p in P[k]], default=0.),
                n_new=sum(len(v) for v in new.values()), new=new, peaks={k: P[k] for k in ref + smp})


def fig_full():
    """figure: whole runs of the standards, the feed, one extract and one raffinate (relative to the sugar peak, offset)"""
    L = (("20261217_Man_1g", "mannose, 1 g/L"), ("20261217_Gal_1g", "galactose, 1 g/L"), ("20261218_Feed_1to10", "feed, diluted 1:10"),
         ("20261217_Ext_11", "extract, Ext 11"), ("20261218_Raf_10", "raffinate, Raf 10"))
    f, a = plt.subplots(figsize=(W2, 70 * MM)); f.subplots_adjust(left=.07, right=.99, top=.98, bottom=.15)
    for j, (k, lab) in enumerate(L):
        t, z, pk, _ = full(k); r = 100 * z / pk; r[(t > FULL[1]) & (t < FULL[2])] = np.nan; o = -6 * j
        a.plot(t, r + o, color="black", lw=.6); a.text(34.6, o + .5, lab, fontsize=6.5, va="bottom", ha="right")
    a.axvspan(FULL[1], FULL[2], color="#eeeeee", lw=0); a.text((FULL[1] + FULL[2]) / 2, 3.6, "galactose, mannose\nand system peak", ha="center", va="top", fontsize=6.3)
    a.plot([23.2, 23.2], [-25, -23], color="black", lw=1); a.text(23.6, -24, "2 % of the sugar peak", va="center", fontsize=6.3)
    a.set_xlim(0, 35); a.set_ylim(-26.5, 4); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("Retention time [min]")
    save(f, "figS_hplc_full")


def main():
    R = {}
    for k, key in (("w10_1", "mix_1Man_0p1Gal_rep1"), ("w10_2", "mix_1Man_0p1Gal_rep2"), ("mix75", "20261217_Mix75"), ("gal1", "20261217_Gal_1g"),
                   ("man1", "20261217_Man_1g"), ("feed1", "20261218_Feed_1to1"), ("feed5", "20261218_Feed_1to5"), ("feed10", "20261218_Feed_1to10"),
                   ("feed10r", "20261218_Feed_1to10_rep1"), ("ext14", "20261218_Ext_14"), ("raf10", "20261218_Raf_10")):
        R[k] = evf(key)
    W10 = 100 * 1.0131 / (1.0131 + .1057)                                 # weighed on day 1: 0.1057 g/L Gal, 1.0131 g/L Man
    # computed mixtures: the day-4 pure standards (independent injections, two days after the templates), nominal 1 g/L each, total 1 g/L
    tg, yg = load("20261217_Gal_1g"); tm, ym = load("20261217_Man_1g"); ym = np.interp(tg, tm, ym)
    MIX = {}
    for xg in (1, 2, 5, 20, 30, 42, 95):
        r = ev(tg, xg / 100 * yg + (1 - xg / 100) * ym); MIX[xg] = 100 - r["pur"]
    # duplicate injections of campaign samples (same vial, later injection); air injections and empty injections excluded
    DUP = [("Ext 9", "20261217_Ext_9"), ("Ext 10", "20261217_Ext_10"), ("Ext 11", "20261217_Ext_11"), ("Ext 14", "20261218_Ext_14"), ("Ext 15", "20261218_Ext_15"),
           ("Raf 5", "20261217_Raf_5"), ("Raf 6", "20261217_Raf_6"), ("Raf 7", "20261217_Raf_7"), ("Raf 9", "20261218_Raf_9"), ("Raf 11", "20261218_Raf_11"),
           ("Feed 1:10", "20261218_Feed_1to10")]
    dup = []
    for n, a in DUP:
        x, y = evf(a), evf(a + "_rep1"); ok = not (x["bad"] or y["bad"]) and min(x["sum"], y["sum"]) > .5 * max(x["sum"], y["sum"])
        dup.append(dict(name=n, ok=ok, pur=(x["pur"], y["pur"]), sum=(x["sum"], y["sum"]), dpur=abs(x["pur"] - y["pur"]), dsum=100 * abs(x["sum"] / y["sum"] - 1)))
    # ---- table
    okd = [d for d in dup if d["ok"]]
    FC = fullcheck(); assert FC["n_new"] == 0, ("peak in a campaign sample that is in no standard and not in the feed", FC["new"])
    rows = [r"\multicolumn{3}{@{}l}{\textit{Prepared samples}} \\",
            rf"weighed mixture (day 2), 2 injections & {W10:.2f} & {R['w10_1']['pur']:.1f}, {R['w10_2']['pur']:.1f} \\",
            rf"mannose and galactose standard, mixed 3:1 by volume (day 4) & 75.0 & {R['mix75']['pur']:.1f} \\",
            rf"galactose standard, 1~g/L (day 4) & 0 & {R['gal1']['pur']:.1f} \\",
            rf"mannose standard, 1~g/L (day 4) & 100 & {R['man1']['pur']:.1f} \\",
            rf"feed, undiluted and diluted 1:5 and 1:10 (twice, day 5) & -- & {min(R[k]['pur'] for k in ('feed1', 'feed5', 'feed10', 'feed10r')):.1f}--{max(R[k]['pur'] for k in ('feed1', 'feed5', 'feed10', 'feed10r')):.1f} \\",
            r"\multicolumn{3}{@{}l}{\textit{Computed mixtures of the two standards of day 4 (1~g/L in total)}} \\"]
    rows += [rf"{xg}~\% galactose & {100 - xg:.0f} & {100 - v:.2f} \\" for xg, v in MIX.items()]      # repeated injections: in the text (hplc_checks.json)
    open(os.path.join(TAB, "tab_hplc_checks.tex"), "w", encoding="utf-8", newline="\n").write("% generated by code/hplc.py\n" + "\n".join(rows) + "\n")
    json.dump(dict(main={k: {a: v for a, v in r.items() if a not in ("A", "q", "res", "t", "y")} for k, r in R.items()}, weighed=W10, computed=MIX,
                   duplicates=dup, dup_max_pur=max(d["dpur"] for d in okd), dup_max_sum_pct=max(d["dsum"] for d in okd), fullrun=FC),
              open(os.path.join(RES, "hplc_checks.json"), "w"), indent=1)
    # ---- figure: templates + feed / extract / raffinate of one sequence (day 4)
    f = plt.figure(figsize=(W2, 82 * MM)); gs = f.add_gridspec(2, 4, height_ratios=[3, 1.1], hspace=.1, wspace=.42, left=.065, right=.99, top=.83, bottom=.13)
    a0 = f.add_subplot(gs[:, 0])
    a0.plot(*GT, color=GAL, label="galactose"); a0.plot(*MT, color=MAN, label="mannose")
    a0.set_xlim(20, 24.5); a0.set_ylim(top=1.45 * max(GT[1].max(), MT[1].max())); a0.set_xlabel("Retention time [min]"); a0.set_ylabel(r"RI signal per g/L [$\mu$RIU$\,$L/g]")
    a0.text(.04, .97, "Standards, 1 g/L", transform=a0.transAxes, fontweight="bold", fontsize=7.5, va="top")
    a0.legend(loc="upper right", bbox_to_anchor=(1., .88), fontsize=6.3, handlelength=1.6); plabel(a0, "a", x=-.3, y=1.03)
    H = []
    for j, (k, lab) in enumerate((("feed10", "Feed, diluted 1:10"), ("ext14", "Extract, Ext 14"), ("raf10", "Raffinate, Raf 10")), 1):
        r = R[k]; A, q = r["A"], r["q"]; t, y = r["t"], r["y"]
        a = f.add_subplot(gs[0, j]); b = f.add_subplot(gs[1, j], sharex=a)
        base = A[:, 2] * q[2] + A[:, 3] * q[3]
        H = [a.plot(t, y, color="black", lw=2.2, alpha=.35, label="measured")[0],
             a.plot(t, A[:, 0] * q[0] + base, color=GAL, lw=1.0, label="galactose (fit)")[0], a.plot(t, A[:, 1] * q[1] + base, color=MAN, lw=1.0, label="mannose (fit)")[0],
             a.plot(t, A @ q, color="black", lw=.8, ls="--", label="sum of the fit")[0]]
        b.plot(t, -r["res"], color="black", lw=.7); b.axhline(0, color=GREY, lw=.5)
        a.set_xlim(20, 24.5); a.set_ylim(top=1.55 * y.max()); a.tick_params(labelbottom=False); b.set_xlabel("Retention time [min]")
        if j == 1: a.set_ylabel(r"RI signal [$\mu$RIU]")
        b.text(.02, .96, "measured " + "−" + " fit", transform=b.transAxes, fontsize=6.3, va="top")
        a.text(.04, .97, lab, transform=a.transAxes, fontweight="bold", fontsize=7.5, va="top")
        a.text(.04, .86, f"Gal {r['gal']:.3f} g/L\nMan {r['man']:.3f} g/L\n{r['pur']:.1f} % mannose", transform=a.transAxes, fontsize=6.5, va="top")
        lim = 1.25 * np.abs(r["res"]).max(); st_ = float(f"{lim / 2:.1g}"); b.set_ylim(-lim, lim); b.set_yticks([-st_, 0, st_])
        plabel(a, "bcd"[j - 1], x=-.24, y=1.04)
    f.legend(handles=H, loc="upper center", bbox_to_anchor=(.62, .995), ncol=4, fontsize=6.8, handlelength=2.0)
    f.align_ylabels()
    save(f, "figS_hplc")
    fig_full()
    print("hplc: whole runs", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in FC.items() if k in ("n_ref", "n_samples", "std_max", "smp_max", "n_new")})
    print("hplc: computed mixtures (Gal % true -> found):", {k: round(v, 2) for k, v in MIX.items()})


if __name__ == "__main__": main()
