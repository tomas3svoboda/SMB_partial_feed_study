"""Graphical abstract (J. Chromatogr. A: at least 531 x 1328 px, h x w; readable at 5 x 13 cm).
Left: the four-column unit with one column per zone and the two feed modes. Right: purity against recovery,
station model (constant, partial feed), the four columns in series in batch (1.25 mL/min), measured samples at cyclic steady state.
python fig_graphical_abstract.py   -> output/figures/graphical_abstract.pdf / .png (data as for fig_purity_recovery)"""
import os, numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from style import plt, MM, BLUE, RED, GREY, save
import figs_paper as FP

K = "black"
def main():
    f = plt.figure(figsize=(135 * MM, 55 * MM))
    a = f.add_axes([0.0, 0.0, 0.47, 1.0]); a.set_xlim(0, 100); a.set_ylim(0, 40); a.axis("off")
    # ring of four columns, one per zone; return line above, feed from above, extract below
    y = 29.0; xs = [6, 29, 52, 75]; w, h = 17, 5.0; yr = 35.5
    for x, z in zip(xs, ("I", "II", "III", "IV")):
        a.add_patch(Rectangle((x, y - h / 2), w, h, fc="#d9d9d9", ec=K, lw=.7, zorder=2)); a.text(x + w / 2, y, f"zone {z}", ha="center", va="center", fontsize=7, zorder=3)
    a.plot([2, 96], [y, y], color=K, lw=.7, zorder=0); a.plot([96, 96, 2, 2], [y, yr, yr, y], color=K, lw=.7, zorder=0)
    a.add_patch(FancyArrowPatch((22, yr), (12, yr), arrowstyle="-|>", mutation_scale=6, lw=.7, color=K))
    a.text(50, yr + 1.3, "4 columns, uneven, $R_\\mathrm{s,1}$ = 0.03", ha="center", va="bottom", fontsize=7)
    a.annotate("", (49.5, y + .2), (49.5, yr - .8), arrowprops=dict(arrowstyle="-|>", lw=.9, color=RED)); a.text(51.0, (y + yr) / 2 + .6, "feed", ha="left", va="center", fontsize=6.8, color=RED)
    a.annotate("", (26.5, y - 5.0), (26.5, y - .2), arrowprops=dict(arrowstyle="-|>", lw=.7, color=K)); a.text(28.0, y - 3.4, "extract", ha="left", va="center", fontsize=6.8)
    # feed modes
    b = f.add_axes([0.09, 0.20, 0.34, 0.25])
    b.step([0, 10], [.2, .2], where="post", color=BLUE, lw=1.3, label="constant")
    b.plot([0, 5, 5, 10], [.4, .4, 0, 0], color=RED, lw=1.3, label="partial")
    b.set_xlim(0, 10); b.set_ylim(0, .5); b.set_xticks([0, 5, 10]); b.set_yticks([0, .2, .4])
    b.set_xlabel("Time in switching period [min]", fontsize=6.5, labelpad=1); b.set_ylabel("$Q_\\mathrm{F}$ [mL/min]", fontsize=6.5, labelpad=1)
    b.tick_params(labelsize=6); b.legend(fontsize=6, loc="upper right", handlelength=1.4, borderpad=.3)
    # purity-recovery
    c = f.add_axes([0.58, 0.19, 0.40, 0.76])
    B = FP.js("paper_sims_B")["rows"]
    S4 = [b for b in FP.js("review_batch")["batch"] if b["var"] == "series4_fittings" and abs(b["Q"] - 1.25) < 1e-6][0]["curve"]
    x, y_ = FP.curve(S4, rmin=.5); c.plot(x, y_, "--", color=K, lw=1.0, label="same 4 columns, batch")
    for prof, col, lab in (("constant", BLUE, "SMB, constant feed"), ("pulsed", RED, "SMB, partial feed")):
        x, y_ = FP.curve(B, "uneven", prof); c.plot(x, y_, color=col, lw=1.4, label=lab)
    for n, p, r, m, z2, ok in FP.RUNS:
        if ok: c.plot(r, p, "o" if m == "pulsed" else "s", ms=4, color=RED if m == "pulsed" else BLUE, mec=K, mew=.4, zorder=5)
    c.axhline(FP.FEED_PUR, color=GREY, lw=.6, ls="-."); c.text(29, FP.FEED_PUR + .6, "feed", fontsize=6.3, color=GREY, ha="right")
    c.set_xlim(0, 30); c.set_ylim(58, 90); c.set_xlabel("Mannose recovery [%]", fontsize=7, labelpad=1); c.set_ylabel("Mannose purity [%]", fontsize=7, labelpad=1)
    c.tick_params(labelsize=6.5); c.legend(fontsize=6, loc="upper right", borderpad=.3, labelspacing=.25, handlelength=1.8)
    save(f, "graphical_abstract")

if __name__ == "__main__":
    main()
