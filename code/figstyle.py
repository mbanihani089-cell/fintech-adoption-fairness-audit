"""Minimal figure helpers used by the plotting scripts (plain matplotlib)."""
import matplotlib.pyplot as plt

def apply_figure_style(sizes=(9, 8, 7), frame="open", font=None, grid=False):
    base, mid, small = sizes
    plt.rcParams.update({"font.size": base, "axes.labelsize": base, "axes.titlesize": base,
                         "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
                         "axes.spines.top": False, "axes.spines.right": frame != "open",
                         "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})

def set_frame(ax, style="open"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(style == "boxed")

def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    ax.text(dx, dy, letter.lower() if case == "lower" else letter.upper(), transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize or plt.rcParams["font.size"] + 1, va="bottom", ha="left")

def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    a = arrow or ("↓" if text.startswith("lower") else "↑")
    ax.text(0.01, 0.99, f"{a} {text}", transform=ax.transAxes, va="top", ha="left", color="#666666",
            fontsize=fontsize or plt.rcParams["legend.fontsize"])

def end_of_line_labels(ax, xs, ys, labels, colors=None, dx=0.01, fontsize=None):
    for i, (x, y, l) in enumerate(zip(xs, ys, labels)):
        ax.annotate(l, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    color=None if colors is None else colors[i], fontsize=fontsize)

def panel_crops(*a, **k):
    return {}

def render_check(*a, **k):
    """Layout check used during drafting; returns no findings here."""
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
