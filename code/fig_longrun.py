"""Whole campaign (SI figure figS_longrun_all, from the start of phase 1): plant RI against the station model.
Plant: results/longrun.npz (longrun.py). Model: results/fig_data.pkl ('per', per-period outlet statistics of the fitted history).
(a) operating schedule, (b) raw extract RI, (c) raw raffinate RI, (d) extract per period (RI mean - period minimum,
divided by the leak-corrected response k(B) of ri_gain.py, in g/L), (e) the same for the raffinate (one fitted gain),
(f) extract purity: model (mean over each full cycle of 4 periods) and HPLC samples.
python fig_longrun.py   (main(False): the 44 h of phase 3 only, not used in the paper)"""
import os, pickle, numpy as np
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from style import plt, MM, W2, BLUE, RED, title, plabel, save, DD
from common import ts, clock
import ri_gain as RG

def nd(x): return mdates.date2num([clock(v) for v in np.atleast_1d(x)])

T_EXP6 = ts("2026-12-16T22:19:45"); T_END = ts("2026-12-18T17:00:00"); T120 = ts("2026-12-17T09:20:35")
ZII = [("2026-12-16T22:19:45", "2026-12-17T10:40:41", "1.850"), ("2026-12-17T10:40:41", "2026-12-18T09:12:53", "1.930"),
       ("2026-12-18T09:12:53", "2026-12-18T17:00:00", "1.970")]
FEED = [("2026-12-16T22:19:45", "2026-12-17T14:51:07", "p"), ("2026-12-17T14:51:07", "2026-12-17T18:01:26", "c"),
        ("2026-12-17T18:01:26", "2026-12-17T22:11:49", "p"), ("2026-12-17T22:11:49", "2026-12-18T01:22:07", "c"),
        ("2026-12-18T01:22:07", "2026-12-18T13:03:16", "p"), ("2026-12-18T13:03:16", "2026-12-18T17:00:00", "c")]
FAULT = [("2026-12-17T18:11:00", "2026-12-17T20:01:00", "feed at half flow"), ("2026-12-18T06:12:00", "2026-12-18T07:42:00", "feed outage")]
LOOP = [("2026-12-17T14:41:00", "2026-12-17T14:51:07")]
# SI version: constant-feed settings before Exp6 (lab notebook; zone II set values, feed 0.370 mL/min unless noted)
ZII0 = [("2026-12-15T11:06:57", "2026-12-15T20:17:34", "1.930"), ("2026-12-15T20:17:34", "2026-12-16T14:12:04", "1.428"),
        ("2026-12-16T14:12:04", "2026-12-16T17:41:35", "1.52"), ("2026-12-16T17:41:35", "2026-12-16T21:26:34", "1.69"),
        ("2026-12-16T21:35:13", "2026-12-16T22:17:00", "")]
FEED0 = [("2026-12-15T11:06:57", "2026-12-16T21:26:34", "c"), ("2026-12-16T21:35:13", "2026-12-16T22:17:00", "c")]
# extract samples (full cycle = 4 periods): HPLC Gal, Man [g/L]; held-out samples were not used in the fit
SMP = [("Ext_9", "2026-12-17T09:20:35", "2026-12-17T10:00:38", (0.794, 1.616), "fit"),
       ("Ext_10", "2026-12-17T14:01:00", "2026-12-17T14:41:00", None, "fit"), ("Ext_11", "2026-12-17T17:21:00", "2026-12-17T18:01:00", None, "fit"),
       ("Ext_12", "2026-12-17T21:21:00", "2026-12-17T22:01:00", None, "fit"), ("Ext_13", "2026-12-18T08:02:46", "2026-12-18T08:42:50", None, "test"),
       ("Ext_14", "2026-12-18T12:03:10", "2026-12-18T12:43:14", None, "fit"), ("Ext_15", "2026-12-18T16:03:34", "2026-12-18T16:43:38", None, "test")]

def main(full=False):
    L = np.load(os.path.join(DD, "longrun.npz")); F = pickle.load(open(os.path.join(DD, "fig_data.pkl"), "rb"))
    t0, t1 = (ts("2026-12-15T11:06:57"), T_END) if full else (ts("2026-12-16T22:00:00"), T_END)   # full: from the start of phase 1
    t, e, r = L["t"], L["ext"], L["raf"]; m = (t >= t0) & (t <= t1); t, e, r = t[m][::5], e[m][::5], r[m][::5]
    P = L["per"]; P = P[(P[:, 0] >= t0) & (P[:, 1] <= t1)]; pm = nd(0.5 * (P[:, 0] + P[:, 1]))
    H = dict(F["HP"], **F["TEST"])
    # model periods on the plant clock (anchor: period 120 starts 17 Dec 09:20:35, Ext_9)
    Q = F.get("per"); G = F["G"]
    if Q is not None:
        ms = T120 + (Q[:, 0] - Q[120, 0]) * 60; mm = nd(ms + Q[:, 1] * 30); ok = (ms >= t0 - 600) & (ms <= t1)
        ext_dm = Q[:, 2] + Q[:, 3] - Q[:, 6]; raf_tot = Q[:, 4] + Q[:, 5] - Q[:, 8]          # g/L above the period minimum
        k = ok & (ms >= T_EXP6)          # before Exp6 the fitted history is a start-state reconstruction, not a timeline
        sel = [np.argmin(np.abs(ms - p0)) for p0 in P[:, 0]]; ii = np.array(sel); good = np.abs(ms[ii] - P[:, 0]) < 120
        gr = float(P[good, 4] @ raf_tot[ii[good]] / (raf_tot[ii[good]] @ raf_tot[ii[good]]))
        cyc = np.convolve(Q[:, 3], np.ones(4), "valid") / np.convolve(Q[:, 2] + Q[:, 3], np.ones(4), "valid")   # cycle k..k+3
        cyc_t = nd(ms[:len(cyc)] + 2 * 600.9)
    f = plt.figure(figsize=(W2, 205 * MM)); gs = f.add_gridspec(6, 1, height_ratios=[.42, 1, 1, .9, .9, 1.15], hspace=.12, top=.95, bottom=.07, left=.09, right=.93)
    ax = [f.add_subplot(gs[0])]; ax += [f.add_subplot(gs[i], sharex=ax[0]) for i in range(1, 6)]
    # (a) schedule
    a = ax[0]
    for s0, s1, kind in FEED + (FEED0 if full else []):
        a.add_patch(Rectangle((nd(ts(s0))[0], .52), nd(ts(s1))[0] - nd(ts(s0))[0], .4, color=RED if kind == "p" else BLUE, lw=0))
    for s0, s1, z in (ZII0 if full else []) + ZII:
        x0, x1 = nd(ts(s0))[0], nd(ts(s1))[0]; a.plot([x0, x1], [.25, .25], color="k", lw=.8)
        a.plot([x0, x0], [.13, .37], color="k", lw=.8)
        if z: a.text(.5 * (x0 + x1), .02, z if full else rf"$Q_\mathrm{{II}}$ = {z} mL/min", ha="center", va="bottom", fontsize=6.5)
    for s0, s1, lab in FAULT:
        a.add_patch(Rectangle((nd(ts(s0))[0], .52), nd(ts(s1))[0] - nd(ts(s0))[0], .4, facecolor="white", edgecolor="k", hatch="////", lw=.5))
    a.set_ylim(0, 1); a.set_yticks([]); a.spines["left"].set_visible(False); a.spines["bottom"].set_visible(False); a.tick_params(axis="x", labelbottom=False, length=0)
    a.text(1.002, .72, "feed", transform=a.transAxes, fontsize=6.5, va="center"); a.text(1.002, .25, "zone II", transform=a.transAxes, fontsize=6.5, va="center")
    h = [Rectangle((0, 0), 1, 1, color=RED, lw=0), Rectangle((0, 0), 1, 1, color=BLUE, lw=0), Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="k", hatch="////", lw=.5)]
    a.legend(h, ["partial feed", "constant feed", "feed fault"], ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), fontsize=6.5, borderpad=.3, handlelength=1.6)
    plabel(a, "a", y=1.05)
    # sample windows in every data panel
    for a in ax[1:]:
        for n, s0, s1, *_ in SMP: a.axvspan(nd(ts(s0))[0], nd(ts(s1))[0], color="#e3e3e3", lw=0, zorder=0)
        for s0, s1 in LOOP: a.axvspan(nd(ts(s0))[0], nd(ts(s1))[0], color="#c8c8c8", lw=0, zorder=0)
    # (b) (c) raw RI
    a = ax[1]; a.plot(nd(t), e, color="k", lw=.25, rasterized=True); a.set_ylabel(r"RI$_\mathrm{E}$ [µRIU]"); title(a, "Extract RI, raw signal"); plabel(a, "b")
    a.set_ylim(-12, 33)
    xl = nd(ts("2026-12-18T06:00:00"))[0]; a.annotate("baseline falls:\nleaking reference cell", (xl, -9.2), xytext=(xl, 16), ha="center", va="bottom", fontsize=6.5,
                                                       arrowprops=dict(arrowstyle="->", lw=.6, color="k"))
    a = ax[2]; a.plot(nd(t), r, color="k", lw=.25, rasterized=True); a.set_ylabel(r"RI$_\mathrm{R}$ [µRIU]"); title(a, "Raffinate RI, raw signal"); plabel(a, "c")
    # (d) (e) per period, mean minus minimum
    a = ax[3]; a.plot(pm, P[:, 3] / RG.k_of_B(P[:, 5]), "o", ms=1.8, mfc=RED, mec=RED, mew=0, label="plant (RI, leak-corrected response)", zorder=3)
    if Q is not None: a.plot(mm[k], ext_dm[k], color="k", lw=.8, label="model")
    a.set_ylabel(r"$\bar{c}_\mathrm{E}-c_\mathrm{E,min}$ [g/L]"); title(a, "Extract RI per period"); plabel(a, "d"); a.legend(loc="upper right"); a.set_ylim(0, 3.3)
    a = ax[4]; a.plot(pm, P[:, 4], "o", ms=1.8, mfc=RED, mec=RED, mew=0, label="plant", zorder=3)
    if Q is not None: a.plot(mm[k], gr * raf_tot[k], color="k", lw=.8, label=f"model (one gain, {gr:.0f} µRIU L/g)")
    a.set_ylabel(r"$\overline{\mathrm{RI}}_\mathrm{R}-\mathrm{RI}_\mathrm{R,min}$ [µRIU]"); title(a, "Raffinate RI per period"); plabel(a, "e"); a.legend(loc="lower left", bbox_to_anchor=(.01, .02), ncol=2); a.set_ylim(0, 640)
    # (f) purity
    a = ax[5]
    if Q is not None:
        kc = (ms[:len(cyc)] >= T_EXP6) & (ms[:len(cyc)] <= t1); a.plot(cyc_t[kc], 100 * cyc[kc], color="k", lw=.8, label="model, mean over one cycle")
    for i, (n, s0, s1, hp, kind) in enumerate(SMP):
        g_, m_ = hp if hp else H[n]; x = nd(.5 * (ts(s0) + ts(s1)))[0]; y = 100 * m_ / (g_ + m_)
        a.plot(x, y, "s", ms=4.2, mfc=RED if kind == "fit" else "white", mec=RED, mew=1, zorder=4,
               label=("HPLC, used in the fit" if kind == "fit" else "HPLC, held out") if n in ("Ext_9", "Ext_13") else None)
        dn = n == "Ext_14"; a.annotate(n.replace("_", " "), (x, y), xytext=(0, -6 if dn else 5), textcoords="offset points", ha="center", va="top" if dn else "bottom", fontsize=6)
    a.set_ylabel("Extract purity [% Man]"); title(a, "Extract purity"); plabel(a, "f"); a.legend(loc="upper left", bbox_to_anchor=(.01, .86))
    a.set_ylim(60, 86)
    for a in ax[1:5]: a.tick_params(axis="x", labelbottom=False)
    # elapsed operating time instead of the plant clock (no dates or clock times in the paper, 21 Dec 2026)
    x0_ = nd(t0)[0]; step_ = 12 if full else 6
    ax[-1].set_xticks([x0_ + h_ / 24 for h_ in range(0, int((t1 - t0) / 3600) + 1, step_)])
    ax[-1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos=None: f"{(x - x0_) * 24:.0f}")); ax[-1].set_xlim(nd(t0)[0], nd(t1)[0])
    ax[-1].set_xlabel("Operating time [h]")
    f.align_ylabels(ax[1:])
    save(f, "figS_longrun_all" if full else "fig_longrun")
    if Q is not None:
        print("raffinate gain", round(gr, 1), "| model cycle purity 116-119 vs 120-123:", round(100 * cyc[116], 2), round(100 * cyc[120], 2))

if __name__ == "__main__": main(True)
