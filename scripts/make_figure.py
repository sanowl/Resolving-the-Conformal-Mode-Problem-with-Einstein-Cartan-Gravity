"""Figure: which directions keep the Euclidean action bounded below?

Writes figures/action_scans_{light,dark}.png.
Colour encodes one thing in every panel: blue = bounded below, orange = runs to -infinity.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecgravity.experiments import conformal_wiggle_scan, r2_endpoint_scan, torsion_scan

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6",
                  bounded="#257de0", unbounded="#f47230"),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#383838",
                 bounded="#338ced", unbounded="#e76624"),
}

ks = np.linspace(0.5, 12, 24)
lams = np.linspace(0, 4, 21)
wig = conformal_wiggle_scan(ks)
tor = torsion_scan(lams)
endpoint, _ = r2_endpoint_scan(lams)

EH = "Einstein-Hilbert, g -> e^(2 phi) g"
EC_LC = "Einstein-Cartan, omega = omega_LC(e^phi e)"
EC_FIXED = "Einstein-Cartan, omega held fixed (paper)"
assert np.allclose(wig[EH], wig[EC_LC]) and np.allclose(tor["vector"], tor["axial"])


def draw(theme_name):
    t = THEMES[theme_name]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": t["text"],
        "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"],
        "axes.edgecolor": t["grid"], "axes.facecolor": t["surface"], "figure.facecolor": t["surface"],
    })
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)

    def style(ax, title, subtitle, xlabel):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=t["text"], pad=22)
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=t["text2"], va="bottom")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=t["grid"], linewidth=0.8)
        ax.axhline(0, color=t["text2"], linewidth=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)

    def line(ax, x, y, bounded, label, marker, xy_label, ha="left"):
        c = t["bounded"] if bounded else t["unbounded"]
        ax.plot(x, y, color=c, linewidth=2, marker=marker, markersize=5, markevery=3,
                markeredgecolor=t["surface"], markeredgewidth=1.2, label=label)
        ax.annotate(label, xy_label, color=t["text"], fontsize=9, ha=ha, va="center")

    a = axes[0]
    style(a, "a. Conformal wiggle  φ = 0.4 sin(kx)", "action per unit volume vs wiggle wavenumber k",
          "wavenumber k")
    line(a, ks, wig[EH], False, "Einstein–Hilbert\n(= Einstein–Cartan with ω\nfollowing the tetrad)", "o",
         (7.6, -58), ha="right")
    line(a, ks, wig[EC_FIXED], True, "Einstein–Cartan, ω held fixed\n(the paper's observation)", "s",
         (6.3, -5))
    a.set_ylabel("Euclidean action  (16πG = Λ = 1)")

    b = axes[1]
    style(b, "b. Torsion at fixed tetrad", "ω = λ K, unit contorsion of each irreducible type",
          "torsion amplitude λ")
    line(b, lams, tor["vector"], True, "vector or axial torsion", "s", (3.05, 27), ha="right")
    line(b, lams, tor["tensor"], False, "tensor torsion\n(16 of 24 directions)", "o",
         (2.1, -9), ha="right")

    c = axes[2]
    style(c, "c. The paper's R²/Λ endpoint (Eq. 30)", "conformal mode minimised out; ω = λ K_tensor",
          "torsion amplitude λ")
    line(c, lams, endpoint, False, "S_min = −R[ω]² / (128πGΛ)", "o", (2.5, -17), ha="right")

    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=t["bounded"], linewidth=2, marker="s", markersize=5, label="bounded below"),
               Line2D([], [], color=t["unbounded"], linewidth=2, marker="o", markersize=5, label="runs to −∞")]
    fig.legend(handles=handles, loc="outside upper right", ncols=2, frameon=False, labelcolor=t["text"])

    out = Path(__file__).resolve().parents[1] / "figures" / f"action_scans_{theme_name}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", out)


for name in THEMES:
    draw(name)
