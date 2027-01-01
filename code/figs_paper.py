"""Manuscript figures (output/figures): fig_scheme (scheme), fig_feed_modes (feedmodes),
fig_onsite (onsite), fig_purity_recovery (pr), fig_mechanism (mech), fig_factors (factors); SI figS_factor_curves (curves), figS_pulsecheck (pulsecheck).
The photographs of the unit are not part of the package. Data: results/ (plant.py, station.py, pulses.py, weekend.py,
ri_gain.py).   python figs_paper.py [name ...]"""
import os, sys, json, pickle, numpy as np
from style import plt, MM, W1, W15, W2, BLUE, RED, OLIVE, ORANGE, GREY, GAL, MAN, title, plabel, save, DD, js
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
import ri_gain as RG

K = "black"
pu = lambda q: 100 * q[1] / (q[0] + q[1])
R = pickle.load(open(os.path.join(DD, "fig_data.pkl"), "rb"))
FEED_PUR = 60.2                                                  # measured feed (HPLC, 1:10 check 60.3 %)
QI_SMB = 2.335                                                   # zone I flow rate of the SMB = second flow rate of the batch benchmark

def curve(rows, tag=None, prof=None, rmin=.3):
    r = [x for x in rows if (tag is None or x.get("tag") == tag) and (prof is None or x["prof"] == prof) and x["rec"] > rmin]
    r.sort(key=lambda x: x["rec"]); return np.array([x["rec"] for x in r]), np.array([x["pur"] for x in r])
def at(rows, tag, prof, rec=10.):
    x, y = curve(rows, tag, prof)
    return float(np.interp(rec, x, y)) if len(x) and x.min() <= rec <= x.max() else np.nan
def has(name): return os.path.exists(os.path.join(DD, name + ".json"))

# measured extracts: purity [%], recovery [%], feed mode, zone II set [mL/min], at cyclic steady state
RUNS = [("Ext_9", 67.1, 40.6, "pulsed", 1.850, True), ("Ext_10", 73.3, 14.4, "pulsed", 1.930, False),
        ("Ext_11", 69.5, 16.7, "constant", 1.930, True), ("Ext_12", 74.7, 11.8, "pulsed", 1.930, True),
        ("Ext_13", 76.4, 12.8, "pulsed", 1.930, True), ("Ext_14", 80.1, 5.3, "pulsed", 1.970, False),
        ("Ext_15", 69.4, 9.5, "constant", 1.970, True)]
CSS_CRIT = 0.5          # at cyclic steady state: model at the sampling time within 0.5 point of its CSS value (plant.py css)
if has("review_css"):
    _c = {r["name"]: abs(r["pur"] - r["at_time"]["pur"]) <= CSS_CRIT for r in js("review_css")["css"]}
    RUNS = [(n, p, r, m, z, _c.get(n, ok)) for n, p, r, m, z, ok in RUNS]

# ------------------------------------------------------------------------------------------------ fig_scheme: unit scheme
def fig_scheme():
    f = plt.figure(figsize=(W2, 72 * MM)); ax = f.add_axes([0, .0, .70, 1]); ax.set_xlim(-2, 104); ax.set_ylim(-3, 47); ax.axis("off")
    y = 27; h = 4.2
    # RI detectors sit in the full zone I / zone III outlet streams, before the extract / raffinate Y-pieces (station P&ID)
    seq = [("tee", "D"), ("zf", r"$V_\mathrm{I,in}$"), ("pump", r"P$_\mathrm{I}$"), ("ca", ""), ("col", "I"), ("ca", ""), ("zf", r"$V_\mathrm{E}$"), ("ri", ""),
           ("out", "E"), ("zf", r"$V_\mathrm{II}$"), ("pump", r"P$_\mathrm{II}$"), ("ca", ""), ("col", "II"), ("ca", ""), ("zf", r"$V_\mathrm{F}$"),
           ("in", "F"), ("ca", ""), ("col", "III"), ("ca", ""), ("zf", r"$V_\mathrm{R}$"), ("ri", ""), ("out", "R"), ("zf", r"$V_\mathrm{IV}$"),
           ("pump", r"P$_\mathrm{IV}$"), ("ca", ""), ("col", "IV"), ("ca", ""), ("zf", r"$V_\mathrm{IV,out}$")]
    wd = dict(tee=2.6, zf=3.0, pump=3.0, ca=1.2, col=9.0, out=3.2, ri=2.6, **{"in": 3.2}); gap = .55
    x = 1.0; pos = []
    for t, s in seq: pos.append((t, s, x, wd[t])); x += wd[t] + gap
    x_end = x - gap; ax.set_xlim(-2, x_end + 3); xm = x_end / 2
    ax.plot([0, x_end + 1.2], [y, y], color=K, lw=.8, zorder=1)                    # main line
    yr = 6.0; ax.plot([x_end + 1.2, x_end + 1.2, 0, 0, pos[0][2]], [y, yr, yr, y, y], color=K, lw=.8, zorder=1)
    ax.add_patch(FancyArrowPatch((xm + 8, yr), (xm - 8, yr), arrowstyle="-|>", mutation_scale=7, lw=.8, color=K))
    ax.add_patch(FancyArrowPatch((x_end + 1.2, y - 6), (x_end + 1.2, y - 13), arrowstyle="-|>", mutation_scale=7, lw=.8, color=K))   # flow: down at the right,
    ax.add_patch(FancyArrowPatch((0, yr + 6), (0, yr + 13), arrowstyle="-|>", mutation_scale=7, lw=.8, color=K))                     # up at the left
    ax.text(xm, yr - 1.3, "return line (closed loop)", ha="center", va="top", fontsize=7)
    for t, s, x0, w in pos:
        xc = x0 + w / 2
        if t == "col":
            ax.add_patch(Rectangle((x0, y - h / 2), w, h, fc="#d9d9d9", ec=K, lw=.8, zorder=3))
            ax.text(xc, y, "column", ha="center", va="center", fontsize=6.5, zorder=4)
            ax.text(xc, y + h / 2 + 7.2, f"Zone {s}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        elif t == "ca":
            ax.add_patch(Rectangle((x0, y - 1.3), w, 2.6, fc="#8c8c8c", ec=K, lw=.6, zorder=3))
        elif t == "zf":
            ax.add_patch(Rectangle((x0, y - 1.3), w, 2.6, fc="white", ec=K, lw=.6, hatch="//////", zorder=3))
            ax.text(xc, y - 2.4, s, ha="center", va="top", fontsize=6.5)
        elif t == "ri":
            ax.add_patch(Rectangle((x0, y - 1.5), w, 3.0, fc="white", ec=K, lw=.6, zorder=3)); ax.text(xc, y, "RI", ha="center", va="center", fontsize=5.5, zorder=4)
        elif t == "pump":
            ax.add_patch(Circle((xc, y), 1.55, fc="white", ec=K, lw=.7, zorder=3))
            ax.add_patch(FancyArrowPatch((xc - .9, y), (xc + 1.0, y), arrowstyle="-|>", mutation_scale=4, lw=.5, color=K, zorder=4))
            ax.text(xc, y + 2.2, s, ha="center", va="bottom", fontsize=6.5)
        elif t in ("out", "in", "tee"):
            ax.plot([xc], [y], "o", ms=2.6, color=K, zorder=4)
            ax.add_patch(FancyArrowPatch((xc + .3, y), (x0 + w + gap - .1, y), arrowstyle="-|>", mutation_scale=6.5, lw=.8, color=K, zorder=5,
                                         shrinkA=0, shrinkB=0))   # flow direction
            if t == "out":                                                      # extract / raffinate leave downwards from the Y-piece (RI is upstream, in the loop)
                ax.add_patch(FancyArrowPatch((xc, y), (xc, y - 12.5), arrowstyle="-|>", mutation_scale=6, lw=.8, color=K))
                ax.text(xc, y - 13.2, "extract" if s == "E" else "raffinate", ha="center", va="top", fontsize=7)
            else:                                                               # eluent / feed enter from above
                c_ = RED if s == "F" else K
                ax.add_patch(FancyArrowPatch((xc, y + 12.5), (xc, y), arrowstyle="-|>", mutation_scale=6, lw=.8, color=c_))
                ax.text(xc, y + 13.2, "feed" if s == "F" else "eluent", ha="center", va="bottom", fontsize=7, color=c_)
                if s == "F":
                    ax.add_patch(Circle((xc, y + 7.0), 1.55, fc="white", ec=RED, lw=.7, zorder=3)); ax.text(xc + 2.0, y + 7.0, r"P$_\mathrm{F}$", ha="left", va="center", fontsize=6.5, color=RED)
    ax.text(xm, -.4, r"$\leftarrow$ every $t^*$ the columns move one position against the flow (16-port valve); pumps, detectors and lines stay in place",
            ha="center", va="top", fontsize=6.3, color=GREY)
    hz = [Patch(fc="white", ec=K, hatch="//////", lw=.6, label="zone-fixed line volume"),
          Patch(fc="#8c8c8c", ec=K, lw=.6, label="column fitting (moves with the column)")]
    ax.legend(handles=hz, loc="center", bbox_to_anchor=(0.5, 0.40), fontsize=6.3, handlelength=1.6)
    plabel(ax, "a", x=0.0, y=.93)
    a2 = f.add_axes([.775, .25, .205, .62]); t = np.linspace(0, 10.015, 801)
    a2.plot(t, np.full_like(t, .198), color=BLUE, label="constant")
    a2.plot(t, np.where(t < 10.015 / 2, .396, 0), color=RED, label="partial")
    a2.plot(t, np.where(t < 10.015 / 4, .792, 0), color=RED, ls=":", lw=1.0, label="first quarter (sim.)")
    a2.set_xlabel("Time in switching period [min]"); a2.set_ylabel("Feed flow rate [mL/min]"); a2.set_xlim(0, 10.015); a2.set_ylim(0, 1.0)
    a2.legend(loc="upper right", fontsize=6.3); plabel(a2, "b", x=-.32, y=1.0)
    save(f, "fig_scheme")

# ------------------------------------------------------------------------------------------------ fig_feed_modes: constant vs partial feed
def fig_feedmodes():
    """Experimental headline: constant against partial feed at equal flow rates. (a) extract over one cycle at zone II 1.970 mL/min
    (RI / leak-corrected response, ri_gain.py) with the model, (b) 1-min extract vials of one period (held out, weekend.py),
    (c) extract purity of all full-cycle samples at t* = 10 min against the zone II flow rate, measured, with the model at CSS.
    One encoding throughout: colour = feed mode (blue constant, red partial), black dashed = model; in (c) filled = at cyclic
    steady state, open = not (as fig_pr), dashed = model at CSS."""
    WK = js("weekend"); g = R["g"]; TP = R["TP"]; z = lambda y_: y_ - np.nanmin(y_); kB = RG.k_of_B
    f = plt.figure(figsize=(W2, 132 * MM)); gs = f.add_gridspec(2, 2, height_ratios=[.82, 1], hspace=.48, wspace=.3, left=.085, right=.985, top=.955, bottom=.075)
    a = f.add_subplot(gs[0, :]); off = 0; GAP = 4
    for n, col, lab_ in (("Ext_15", BLUE, "Constant feed"), ("Ext_14", RED, "Partial feed")):
        for p in range(4):
            t = g + off + p * TP; y_ = R["D"][n][p][0]
            if col == RED: a.axvspan(off + p * TP, off + p * TP + TP / 2, color=RED, alpha=.07, lw=0)
            a.plot(t, z(y_) / kB(np.nanmin(y_)), color=col, lw=1.1, label=(lab_.lower() + ", measured (RI)") if p == 0 else None)
            a.plot(t, z(R["mo"][n][p][0]), color=K, lw=.9, ls="--", label="model" if (p == 0 and off > 0) else None)
        a.text(off + 2 * TP, 1.0, lab_, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, fontweight="bold")
        if col == RED: a.text(off + TP / 4, .86, "feed on", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5, color=RED)
        off += 4 * TP + GAP
    a.set_ylim(0, a.get_ylim()[1] * 1.18); a.set_xlim(-1, off - GAP + 1)
    a.set_xticks(list(np.arange(0, 41, 10)) + list(np.arange(0, 41, 10) + 4 * TP + GAP)); a.set_xticklabels([str(v) for v in range(0, 41, 10)] * 2)
    a.set_xlabel(r"Time in cycle [min] (four switching periods, $Q_\mathrm{II}$ = 1.970 mL/min)"); a.set_ylabel("Extract concentration [g/L]\n(above period minimum)")
    a.legend(loc="upper right", bbox_to_anchor=(.995, .86), fontsize=6.5); plabel(a, "a", x=-.07)
    # (b) 1-min vials of one period at the same flow rates (F036: no sample injected)
    b = f.add_subplot(gs[1, 0])
    b.axvspan(0, TP / 2, color=RED, alpha=.07, lw=0); b.text(TP / 4, 63.2, "feed on (partial)", ha="center", fontsize=6.5, color=RED)
    for key, col, lab_ in (("constant", BLUE, "constant feed, HPLC"), ("partial", RED, "partial feed, HPLC")):
        e = WK["ext_vials"][key]
        for k, (h_, m_, ok) in enumerate(zip(e["hp"], e["mod"], e["ok"])):
            if ok: b.plot([k, k + 1], [pu(h_)] * 2, color=col, lw=1.6, label=lab_)
            b.plot([k, k + 1], [pu(m_)] * 2, color=K, lw=.9, ls="--", label="model")
        if key == "partial": b.text(.5, pu(e["mod"][0]) + 1.2, "no\nsample", ha="center", va="bottom", fontsize=6, color=GREY, linespacing=1.0)
        b.text(TP - .1, e["mean_pur"] + (-2.6 if key == "constant" else 2.2), f"period mean {e['mean_pur']:.1f} %", color=col, fontsize=6.5, ha="right", va="center")
    h_, l_ = b.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h_, l_): seen.setdefault(ll, hh)
    b.legend(list(seen.values()), list(seen.keys()), loc="upper right", fontsize=6.3, ncol=2, columnspacing=1.0)
    b.set_xlim(0, TP); b.set_ylim(62, 96); b.set_xlabel("Collection time in switching period [min]"); b.set_ylabel("Mannose purity in 1-min vial [%]")
    plabel(b, "b", x=-.17)
    # (c) all full-cycle extract samples at t* = 10 min: measured (filled: at CSS, open: not), model at CSS (lines)
    c = f.add_subplot(gs[1, 1]); rc = {r["name"]: r for r in js("review_css")["css"]}
    jit = {"Ext_10": -.006, "Ext_12": 0., "Ext_13": .006}
    for m, col in (("constant", BLUE), ("pulsed", RED)):
        pts = sorted({(z2, rc[n]["pur"]) for n, p, r, mm, z2, ok in RUNS if mm == m and n in rc})
        c.plot([q for q, _ in pts], [v for _, v in pts], "--", color=col, lw=1.0, zorder=2)
    for n, p, r, m, z2, ok in RUNS:
        col = RED if m == "pulsed" else BLUE; mk = "o" if m == "pulsed" else "s"
        c.plot(z2 + jit.get(n, 0.), p, mk, ms=5.5, mfc=col if ok else "white", mec=col, mew=1.1, zorder=4)
    for x, y, s_, col in ((1.850, 64.9, "R = 40.6 %", RED), (1.930, 72.0, "R = 11.8–14.4 %", RED), (1.930, 67.3, "R = 16.7 %", BLUE),
                          (1.970, 67.3, "R = 9.5 %", BLUE), (1.970, 85.6, "R = 5.3 %", RED)):
        c.text(x, y, s_, color=col, fontsize=6.3, ha="center", va="center")
    c.set_xlim(1.825, 1.995); c.set_ylim(62, 88); c.set_xticks([1.85, 1.89, 1.93, 1.97])
    c.set_xlabel(r"Zone II flow rate $Q_\mathrm{II}$ (set) [mL/min]"); c.set_ylabel("Mannose purity in extract [%]")
    hc = [Line2D([], [], marker="s", ls="none", color=BLUE, ms=5.5), Line2D([], [], marker="o", ls="none", color=RED, ms=5.5),
          Line2D([], [], marker="o", ls="none", mfc="white", mec=K, mew=1.1, ms=5.5), Line2D([], [], color=K, lw=1.0, ls="--")]
    c.legend(hc, ["constant feed, measured", "partial feed, measured", "not at cyclic steady state", "model at cyclic steady state"],
             loc="upper left", fontsize=6.3, labelspacing=.35)
    c.text(.02, .7, "R: measured mannose recovery", transform=c.transAxes, fontsize=6.3, color=GREY, va="top")
    plabel(c, "c", x=-.2)
    save(f, "fig_feed_modes")

# ------------------------------------------------------------------------------------------------ fig_onsite
def fig_onsite():
    """Predictions written on site before the HPLC result (data/plant/onsite_predictions.csv) against the HPLC of this work
    (data/hplc/samples.csv): (a) every full-cycle extract sample, (b) the differences between operating points that the
    decisions rested on. The complete record (times, ranges, offsets) is the SI table of the predictions made on site (make_numbers.py, tab_onsite.tex)."""
    import csv
    from common import DATA
    hs = {r["sample"]: (float(r["Gal"]), float(r["Man"])) for r in csv.DictReader(open(os.path.join(DATA, "hplc", "samples.csv"), encoding="utf-8"))}
    fx = lambda s: float(s) if s.strip() else None
    OS = {}
    for r in csv.DictReader(open(os.path.join(DATA, "plant", "onsite_predictions.csv"), encoding="utf-8")):
        n = r["sample"]; OS[n] = dict(pm=pu(hs[n]), lo=fx(r["pred_lo"]), hi=fx(r["pred_hi"]), ol=fx(r["offs_lo"]), oh=fx(r["offs_hi"]),
                                      model=r["model"], feed=r["feed"], low=sum(hs[n]) < .15)
    f = plt.figure(figsize=(W2, 80 * MM)); a = f.add_axes([.075, .14, .36, .8]); b = f.add_axes([.62, .14, .365, .8])
    lo_, hi_ = 52, 83
    a.plot([lo_, hi_], [lo_, hi_], color=K, lw=.6, zorder=1)
    for d_ in (-2, 2): a.plot([lo_, hi_], [lo_ + d_, hi_ + d_], color=GREY, lw=.5, ls=":", zorder=1)
    for n, v in OS.items():
        late = v["model"] in ("D", "E"); col = (RED if v["feed"] == "partial" else BLUE) if late else GREY; mk = "o" if v["feed"] == "partial" else "s"
        x = v["pm"]
        if v["lo"] is not None:
            y = (v["lo"] + v["hi"]) / 2
            if v["hi"] - v["lo"] > .15: a.plot([x, x], [v["lo"], v["hi"]], color=col, lw=1.0, zorder=3)
            a.plot(x, y, mk, ms=4.6, mfc=col if late else "white", mec=col, mew=.9, zorder=4)
        if v["ol"] is not None:
            yo = (v["ol"] + v["oh"]) / 2
            if v["lo"] is not None: a.plot([x, x], [(v["lo"] + v["hi"]) / 2, yo], color=col, lw=.5, ls="-", zorder=2)
            if v["oh"] - v["ol"] > .15: a.plot([x, x], [v["ol"], v["oh"]], color=col, lw=.6, zorder=3)
            a.plot(x, yo, mk, ms=4.6, mfc="white", mec=col, mew=.9, zorder=4)
        if not late:                                                   # phases 1-3: models A-C
            ys_ = [(v["lo"] + v["hi"]) / 2] if v["lo"] is not None else []
            ys_ += [(v["ol"] + v["oh"]) / 2] if v["ol"] is not None else []
            lab_ = "Ext " + n[3:].lstrip("_") + (r"$^{*}$" if v["low"] else "")
            if n == "Ext_3": a.text(x, max(ys_) + .7, lab_, fontsize=6.2, color=GREY, ha="center", va="bottom")     # above: Ext 7 is to the left
            elif n == "Ext5": a.text(x - .8, float(np.mean(ys_)), lab_, fontsize=6.2, color=GREY, ha="right", va="center")
            else: a.text(x + .8, float(np.mean(ys_)), lab_, fontsize=6.2, color=GREY, ha="left", va="center")
    a.set_xlim(lo_, hi_); a.set_ylim(lo_, hi_); a.set_aspect("equal", adjustable="box")
    a.set_xlabel("Measured extract purity (HPLC) [%]"); a.set_ylabel("Extract purity predicted before the analysis [%]")
    hA = [Line2D([], [], marker="o", ls="none", color=RED, ms=4.6), Line2D([], [], marker="s", ls="none", color=BLUE, ms=4.6),
          Line2D([], [], marker="o", ls="none", mfc="white", mec=K, ms=4.6), Line2D([], [], marker="s", ls="none", mfc="white", mec=GREY, ms=4.6)]
    a.legend(hA, ["partial feed", "constant feed", "with offset from the preceding samples", "models A–C (phases 1–3)"],
             loc="upper left", fontsize=6.0, labelspacing=.3, handletextpad=.3)
    plabel(a, "a", x=-.2, y=1.0)
    # (b) differences between operating points: predicted by model E (range: isotherm fixed / re-estimated) and measured
    D = [("Partial against constant feed,\n" + r"$Q_\mathrm{II}$ = 1.930 mL/min", "Ext_13", "Ext_11"),
         ("Partial against constant feed,\n" + r"$Q_\mathrm{II}$ = 1.970 mL/min", "Ext_14", "Ext_15"),
         ("Constant feed,\n" + r"$Q_\mathrm{II}$ = 1.970 against 1.930 mL/min", "Ext_15", "Ext_11")]
    PB = "#bdbdbd"
    for k, (lab_, p_, q_) in enumerate(D):
        P, Q = OS[p_], OS[q_]; y = -k; dm = P["pm"] - Q["pm"]
        b.plot([P["lo"] - Q["hi"], P["hi"] - Q["lo"]], [y, y], color=PB, lw=6, solid_capstyle="butt", zorder=2)
        b.plot(dm, y, "D", ms=5, color=K, zorder=4)
        b.text(max(dm, P["hi"] - Q["lo"]) + .5, y, f"{dm:+.1f}".replace("-", "−"), fontsize=6.5, ha="left", va="center")
    b.axvline(0, color=GREY, lw=.5)
    b.set_yticks([0, -1, -2]); b.set_yticklabels([d[0] for d in D], fontsize=6.6); b.tick_params(axis="y", length=0)
    b.set_ylim(-2.7, .7); b.set_xlim(-3, 13); b.set_xlabel("Difference in extract purity [points]")
    b.legend([Line2D([], [], color=PB, lw=6), Line2D([], [], marker="D", ls="none", color=K, ms=5)],
             ["predicted on site (model E)", "measured (HPLC)"], loc="lower right", fontsize=6.2)
    plabel(b, "b", x=-.5, y=1.0)
    save(f, "fig_onsite")

# ------------------------------------------------------------------------------------------------ fig_purity_recovery
def fig_pr():
    """SMB (station model at CSS) against batch elution on the same columns, with the measured extract samples. The model at
    the sampling time is in the tables of the samples (tab_fullcycle, tab_points), the measured late cuts of the single-column
    pulses in the batch table (tab_batch)."""
    B = js("paper_sims_B")["rows"]; f, ax = plt.subplots(figsize=(W15, 86 * MM)); f.subplots_adjust(left=.1, right=.98, top=.97, bottom=.13)
    RB = js("review_batch")["batch"]; bc = lambda v, q=1.25: [b for b in RB if b["var"] == v and abs(b["Q"] - q) < 1e-6][0]["curve"]
    x1, y1 = curve(bc("series4_fittings", 1.25), rmin=.5); x2, y2 = curve(bc("series4_fittings", QI_SMB), rmin=.5)
    xs = np.linspace(max(x1.min(), x2.min()), min(x1.max(), x2.max(), 50), 300); ya, yb = np.interp(xs, x1, y1), np.interp(xs, x2, y2)
    ax.fill_between(xs, np.minimum(ya, yb), np.maximum(ya, yb), color="#d4d4d4", lw=0, zorder=1)
    x, y = curve(bc("fittings", 1.25), rmin=.5); ax.plot(x, y, "--", color=K, lw=.9, zorder=2)
    for prof, c in (("constant", BLUE), ("pulsed", RED)):
        x, y = curve(B, "uneven", prof); ax.plot(x, y, color=c, lw=1.5, zorder=3)
    for n, p, r, m, z2, ok in RUNS:
        c = RED if m == "pulsed" else BLUE; mk = "o" if m == "pulsed" else "s"
        ax.plot(r, p, mk, ms=5.2, mfc=c if ok else "white", mec=c, mew=1.0, zorder=6)
    ax.axhline(FEED_PUR, color=GREY, lw=.6, ls="-.", zorder=1); ax.text(49.5, FEED_PUR + .45, f"feed, {FEED_PUR:.1f} %", fontsize=6.5, color=GREY, ha="right")
    # direct labels of the SMB curves; the batch references in the legend
    ax.text(19.5, 77.0, "SMB, partial feed", color=RED, fontsize=7, ha="left", va="bottom")
    ax.text(30, 70.0, "SMB, constant feed", color=BLUE, fontsize=7, ha="left", va="bottom")
    ax.set_xlim(0, 50); ax.set_ylim(58, 88); ax.set_xlabel("Mannose recovery in extract [%]"); ax.set_ylabel("Mannose purity in extract [%]")
    h = [Line2D([], [], marker="o", ls="none", color=RED, ms=5), Line2D([], [], marker="s", ls="none", color=BLUE, ms=5),
         Line2D([], [], marker="o", ls="none", mfc="white", mec=K, ms=5), Patch(fc="#d4d4d4", ec="none"), Line2D([], [], ls="--", color=K, lw=.9)]
    ax.legend(h, ["measured, partial feed", "measured, constant feed", "not at cyclic steady state",
                  "batch, four columns in series\n(band: 1.25–2.335 mL/min)", "batch, one column"], loc="upper right", fontsize=6.5, labelspacing=.35)
    save(f, "fig_purity_recovery")

# ------------------------------------------------------------------------------------------------ fig_mechanism
N_IN = 20                                            # grid points of the zone III inlet region (as make_numbers zIIIin-*)
def fig_mech():
    """Model of the unit at Q_II = 1.970 mL/min, constant feed left and partial feed right in both rows. (a, b) extract over one period,
    (c) instantaneous extract purity, (d, e) liquid concentrations in the four columns at mid period and at the end of the period, with the
    inlet region of the zone III column at the switch marked (the column that moves on to zone II)."""
    P = R["periods"]; Z = np.load(os.path.join(DD, "profiles.npz")); L = float(Z["L"])
    f = plt.figure(figsize=(W2, 122 * MM)); gs = f.add_gridspec(2, 3, height_ratios=[1, 1.08], hspace=.45, wspace=.34, left=.07, right=.985, top=.955, bottom=.08)
    a = [f.add_subplot(gs[0, i]) for i in range(3)]
    for ax, i, mode in ((a[0], 307, "Constant feed"), (a[1], 283, "Partial feed")):
        _, T, t, y = P[i]
        ax.plot(t, y[:, 1], color=MAN, label="mannose"); ax.plot(t, y[:, 0], color=GAL, label="galactose")
        if mode.startswith("Partial"):
            ax.axvspan(0, T / 2, color=RED, alpha=.07, lw=0); ax.text(T / 4, .8, "feed on", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=RED)
        ax.set_xlim(0, T); ax.set_xlabel("Time in switching period [min]"); ax.set_ylabel("Extract concentration [g/L]")
        title(ax, mode + " (model)", "right")
    a[0].legend(loc="center right", fontsize=6.3)
    ym = max(x.get_ylim()[1] for x in a[:2]) * 1.08; [x.set_ylim(0, ym) for x in a[:2]]
    for i, mode, c in ((307, "constant feed", BLUE), (283, "partial feed", RED)):
        _, T, t, y = P[i]; m = (y[:, 0] + y[:, 1]) > .02; a[2].plot(t[m], 100 * y[m, 1] / (y[m, 0] + y[m, 1]), color=c, label=mode)
    a[2].axhline(FEED_PUR, color=GREY, lw=.6, ls="-."); a[2].text(R["TP"] - .1, FEED_PUR + 1, "feed", color=GREY, fontsize=6.3, ha="right", va="bottom")
    a[2].set_xlim(0, R["TP"]); a[2].set_ylim(55, 100); title(a[2], "Extract purity (model)", "left")
    a[2].set_xlabel("Time in switching period [min]"); a[2].set_ylabel("Instantaneous mannose purity [%]")
    a[2].text(5, 84.2, "partial feed", color=RED, fontsize=6.8, ha="center", va="bottom"); a[2].text(5, 67.6, "constant feed", color=BLUE, fontsize=6.8, ha="center", va="top")
    for ax, s_ in zip(a, "abc"): plabel(ax, s_, x=-.26)
    gs2 = gs[1, :].subgridspec(1, 2, wspace=.12); b = [f.add_subplot(gs2[0, i]) for i in range(2)]
    xx = np.linspace(0, L, Z["constant_9.9"].shape[1]); GP = 70
    for ax, mode, lab_ in ((b[0], "constant", "Constant feed (model)"), (b[1], "pulsed", "Partial feed (model)")):
        for s_, ls, lw in ((5, "--", .9), (9.9, "-", 1.2)):
            A = Z[f"{mode}_{s_:g}"]
            for j in range(4):
                X = xx + j * (L + GP)
                ax.plot(X, A[j, :, 1], ls, color=MAN, lw=lw); ax.plot(X, A[j, :, 0], ls, color=GAL, lw=lw)
        for j, zn in enumerate(("I", "II", "III", "IV")):
            ax.axvspan(j * (L + GP), j * (L + GP) + L, color="#f2f2f2", lw=0, zorder=0)
            ax.text(j * (L + GP) + L / 2, 1.0, f"Zone {zn}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        A = Z[f"{mode}_9.9"][2][:N_IN]; x0 = 2 * (L + GP); x1 = x0 + xx[N_IN - 1]; tot = A.sum(1).mean(); pur = 100 * A[:, 1].sum() / A.sum()
        ax.axvspan(x0, x1, color=K, alpha=.13, lw=0, zorder=0)
        ax.annotate(f"inlet of the zone III column\nat the switch (moves to zone II):\n{tot:.1f} g/L, {pur:.0f} % mannose", xy=((x0 + x1) / 2, A[0, 1] + .35),
                    xytext=(x0 - 15, 8.4), ha="center", va="bottom", fontsize=6.3, arrowprops=dict(arrowstyle="->", lw=.6, color=K, shrinkB=0))
        ax.set_xlim(-10, 4 * L + 3 * GP + 10); ax.set_xticks([j * (L + GP) + v for j in range(4) for v in (0, L)]); ax.set_xticklabels(["0", f"{L:.0f}"] * 4, fontsize=6)
        ax.set_xlabel("Axial position in column [mm]")
        ax.text(.01, .97, lab_, transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=8)
    [x.set_ylim(0, 11.2) for x in b]
    b[0].set_ylabel("Liquid concentration [g/L]"); b[1].set_yticklabels([])
    h = [Line2D([], [], color=K, lw=1.2), Line2D([], [], color=K, ls="--", lw=.9)]
    b[1].legend(h, ["end of period (switch)", "mid period (5 min)"], loc="upper left", bbox_to_anchor=(.0, .62), fontsize=6.2, ncol=1)
    plabel(b[0], "d", x=-.12, y=1.08); plabel(b[1], "e", x=-.05, y=1.08)
    save(f, "fig_mechanism")

# ------------------------------------------------------------------------------------------------ fig_factors: factors at 10 % recovery
def factor_rows():
    B, C_, E, D = js("paper_sims_B")["rows"], js("paper_sims_C")["rows"], js("sim_E")["rows"], js("paper_sims_D")["rows"]; V = js("paper_sims_V0")
    rows = [("Station model (fitted)", at(B, "uneven", "constant"), at(B, "uneven", "pulsed"), "station"),
            ("Four equal columns", at(C_, "equal", "constant"), at(C_, "equal", "pulsed"), "column set")]
    if has("paper_sims_C2"):
        C2 = js("paper_sims_C2")["rows"]; rows.append(("Uneven dispersion (Bo per column)", at(C2, "uneven Bo", "constant"), at(C2, "uneven Bo", "pulsed"), "column set"))
    for t, lab in (("no V2/V4", "Without zone II/IV pump lines"), ("no V2/V4/VD", "... and without column fittings"), ("none", "Without any extra-column volume")):
        if any(r["tag"] == t for r in V): rows.append((lab, at(V, t, "constant"), at(V, t, "pulsed"), "extra-column volume"))
    for t, lab in (("Bo x0.5", r"Bodenstein number $\times$0.5"), ("Bo x2.0", r"Bodenstein number $\times$2"), ("Bo x4.0", r"Bodenstein number $\times$4")):
        rows.append((lab, at(E, t, "constant"), at(E, t, "pulsed"), "dispersion"))
    for t, lab in (("sel x1.05", r"Mannose affinity $\times$1.05"), ("sel x1.1", r"Mannose affinity $\times$1.10")):
        rows.append((lab, at(E, t, "constant"), at(E, t, "pulsed"), "selectivity"))
    for t, lab in (("4 (1-1-1-1)", "Ideal unit, 4 columns (1-1-1-1)"), ("6 (1-2-2-1)", "Ideal unit, 6 columns (1-2-2-1)"), ("8 (2-2-2-2)", "Ideal unit, 8 columns (2-2-2-2)")):
        rows.append((lab, at(D, t, "constant"), at(D, t, "pulsed"), "columns per zone"))
    if has("review_eqads"):                                                     # 6 and 8 columns with the adsorbent of the 4-column unit
        Q_ = js("review_eqads")["rows"]
        for t, lab in (("6 (1-2-2-1) equal adsorbent", "6 columns, adsorbent of 4 columns"), ("8 (2-2-2-2) equal adsorbent", "8 columns, adsorbent of 4 columns")):
            i = [k for k, r in enumerate(rows) if r[0].startswith("Ideal unit, " + t[0])][0]
            rows.insert(i + 1, (lab, at(Q_, t, "constant"), at(Q_, t, "pulsed"), "columns per zone"))
    return rows

def fig_factors():
    rows = factor_rows(); S = js("paper_sims_single")["curve"]; xs, ys = curve(S, rmin=.5); single = float(np.interp(10, xs, ys))
    json.dump([r[:3] for r in rows] + [("one column, batch", single, None)], open(os.path.join(DD, "fig8_values.json"), "w"), indent=1)
    f, ax = plt.subplots(figsize=(W15, 98 * MM)); f.subplots_adjust(left=.42, right=.98, top=.93, bottom=.1)
    yy = []; y_ = 0; last = None; seps = []
    for r in rows:
        if last is not None and r[3] != last: y_ -= .6; seps.append(y_ + .3)
        yy.append(y_); y_ -= 1; last = r[3]
    for y0, (n, c, p, g) in zip(yy, rows):
        ax.plot([c, p], [y0, y0], color=GREY, lw=.7, zorder=1)
        if np.isfinite(c): ax.plot(c, y0, "s", color=BLUE, ms=4.5, zorder=3)
        if np.isfinite(p): ax.plot(p, y0, "o", color=RED, ms=4.5, zorder=3)
    for s in seps: ax.axhline(s, color="#d0d0d0", lw=.5)
    RB = js("review_batch")["batch"]; at10 = lambda v, q=1.25: [b for b in RB if b["var"] == v and abs(b["Q"] - q) < 1e-6][0]["at_rec"]["10"]
    sf = at10("fittings"); s4 = sorted((at10("series4_fittings"), at10("series4_fittings", QI_SMB)))
    ax.axvspan(s4[0], s4[1], color="#dcdcdc", lw=0, zorder=0)                      # four columns in series, 1.25 and Q_I
    ax.text(s4[1] + .4, yy[0] + 1.0, "four columns\nin series, batch", fontsize=6.3, ha="left", va="bottom")
    ax.axvline(sf, color=K, ls="--", lw=.8)
    ax.text(sf - .35, yy[-1] - .5, "one column, batch", fontsize=6.3, rotation=90, ha="right", va="bottom")   # clear of the y axis
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=7); ax.set_xlabel("Mannose purity at 10 % recovery [%]")
    ax.set_xlim(65, 100); ax.set_ylim(yy[-1] - .8, yy[0] + 2.4); ax.tick_params(axis="y", length=0)
    ax.legend([Line2D([], [], marker="s", ls="none", color=BLUE, ms=4.5), Line2D([], [], marker="o", ls="none", color=RED, ms=4.5)],
              ["constant feed", "partial feed"], loc="upper right", fontsize=6.5)
    save(f, "fig_factors")

# ------------------------------------------------------------------------------------------------ figS_factor_curves
def fig_curves():
    B, E, D, V = js("paper_sims_B")["rows"], js("sim_E")["rows"], js("paper_sims_D")["rows"], js("paper_sims_V0")
    f, axs = plt.subplots(2, 2, figsize=(W2, 128 * MM), sharey=True); f.subplots_adjust(left=.075, right=.985, top=.965, bottom=.075, hspace=.32, wspace=.08)
    axs = axs.ravel()
    def pair(ax, rows, tag, lab, ls):
        for prof, c in (("constant", BLUE), ("pulsed", RED)):
            x, y = curve(rows, tag, prof, rmin=.5)
            if len(x): ax.plot(x, y, ls, color=c, lw=1.2)
        ax.plot([], [], ls, color=K, lw=1.0, label=lab)
    pair(axs[0], B, "uneven", "station", "-")
    for t, lab, ls in (("no V2/V4", "no pump lines", "--"), ("no V2/V4/VD", "no pump lines, no fittings", ":"), ("none", "no extra-column volume", "-.")):
        if any(r["tag"] == t for r in V): pair(axs[0], V, t, lab, ls)
    title(axs[0], "Extra-column volume", "left")
    for t, lab, ls in (("Bo x0.5", r"$Bo\times$0.5", ":"), ("sel x1.0", r"$Bo\times$1 (station)", "-"), ("Bo x2.0", r"$Bo\times$2", "--"), ("Bo x4.0", r"$Bo\times$4", "-.")):
        pair(axs[1], E, t, lab, ls)
    title(axs[1], "Dispersion", "left")
    for t, lab, ls in (("sel x1.0", r"$\times$1.00 (station)", "-"), ("sel x1.05", r"$\times$1.05", "--"), ("sel x1.1", r"$\times$1.10", ":"), ("sel x1.25", r"$\times$1.25", "-.")):
        pair(axs[2], E, t, "mannose affinity " + lab, ls)
    title(axs[2], "Selectivity", "left")
    for t, ls in (("4 (1-1-1-1)", "-"), ("6 (1-2-2-1)", "--"), ("8 (2-2-2-2)", ":")):
        pair(axs[3], D, t, "ideal, " + t.split()[0] + " columns " + t.split()[1], ls)
    title(axs[3], "Columns per zone (ideal units)", "left")
    for ax, s in zip(axs, "abcd"):
        ax.set_xlim(0, 45); ax.set_ylim(50, 104.5); ax.legend(fontsize=6.2, loc="lower left"); plabel(ax, s, x=-.07 if s in "ac" else -.03)
        ax.axhline(FEED_PUR, color=GREY, lw=.5, ls="-.")
    for ax in axs[2:]: ax.set_xlabel("Mannose recovery in extract [%]")
    for ax in axs[::2]: ax.set_ylabel("Mannose purity in extract [%]")
    axs[1].legend(handles=axs[1].get_legend_handles_labels()[0] + [Line2D([], [], color=BLUE), Line2D([], [], color=RED)],
                  labels=axs[1].get_legend_handles_labels()[1] + ["constant feed", "partial feed"], fontsize=6.2, loc="upper right", bbox_to_anchor=(1, .93))
    save(f, "figS_factor_curves")

# ------------------------------------------------------------------------------------------------ Fig. S pulse check
def fig_pulsecheck():
    pc = js("pulse_check"); A = pc["fits"]["A"]["rows"]
    f, axs = plt.subplots(1, 4, figsize=(W2, 58 * MM), sharey=True); f.subplots_adjust(left=.065, right=.99, top=.9, bottom=.2, wspace=.08)
    for ax, r in zip(axs, sorted(A, key=lambda r: r["column"])):
        Q = r["Q"]; t = np.array(r["t"]); V = t * Q; yp = np.array(r["y_path"]); yc = np.array(r["y_col"]); tm = np.array(r["tm"]); ym = np.array(r["ym"])
        for k, c in ((0, GAL), (1, MAN)):
            ax.plot(V, yp[:, k], color=c, lw=1.1); ax.plot(V, yc[:, k], ":", color=c, lw=.9)
            ax.plot(tm * Q, ym[:, k], "o", ms=3.4, mfc=c, mec=c)
        title(ax, f"Column {r['column']}", "right"); ax.text(.98, .86, f"{Q:.2f} mL/min", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.set_xlim(5, 40); ax.set_xlabel("Eluted volume [mL]")
    axs[0].set_ylabel("Concentration [g/L]"); axs[0].set_ylim(0, 8.2)
    axs[0].legend([Line2D([], [], color=K), Line2D([], [], color=K, ls=":"), Line2D([], [], marker="o", ls="none", color=K, ms=3.4),
                   Line2D([], [], color=GAL), Line2D([], [], color=MAN)], ["model + pulse path", "column only", "fractions (HPAEC)", "galactose", "mannose"],
                  loc="upper left", fontsize=5.8, labelspacing=.25)
    save(f, "figS_pulsecheck")

if __name__ == "__main__":
    ALL = dict(scheme=fig_scheme, feedmodes=fig_feedmodes, onsite=fig_onsite, pr=fig_pr, mech=fig_mech, factors=fig_factors, curves=fig_curves, pulsecheck=fig_pulsecheck)
    for n in (sys.argv[1:] or ALL): ALL[n]()
