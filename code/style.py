"""Figure style of the paper: Times, L-shaped axes with outward ticks, no grid, framed legends, units in square brackets,
bold panel titles inside the plot, blue/red pairs. Figures go to output/figures (PDF 600 dpi, PNG 300 dpi)."""
import os, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES as DD, FIG as HERE

MM = 1 / 25.4; W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM          # J. Chromatogr. A: single, 1.5 and double column
BLUE, RED = "#1f5aa6", "#d0312d"                                    # constant feed / galactose  |  pulsed feed / mannose
OLIVE, ORANGE, GREY, PINK = "#5b6b1f", "#e8912d", "#6e6e6e", "#c77fa0"
GAL, MAN = BLUE, RED

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Tinos", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.3, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "legend.borderpad": .4, "legend.handlelength": 2.2, "patch.linewidth": .6,
    "savefig.dpi": 600, "pdf.fonttype": 42})


def js(n):
    """a result file of results/"""
    return json.load(open(os.path.join(DD, n + ".json")))


def title(ax, s, loc="left"):
    """bold panel title inside the axes"""
    ax.text(.02 if loc == "left" else .98, .98, s, transform=ax.transAxes, ha=loc, va="top", fontweight="bold", fontsize=8)


def plabel(ax, s, x=-.085, y=1.03):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")


def save(f, name, dpi=None):
    f.savefig(os.path.join(HERE, name + ".pdf"), dpi=dpi or 600, metadata={"CreationDate": None})
    f.savefig(os.path.join(HERE, name + ".png"), dpi=300); plt.close(f); print("written", name)
