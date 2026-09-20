# -*- coding: utf-8 -*-
"""
Conceptual figure (not based on data): how the proposed search proceeds
=============================================
An **illustrative figure explaining the algorithm**, placed near Algorithm 1
of the paper. It is not based on data: the behavior of the proposed method is
shown in two rows on a schematic one-dimensional likelihood curve.

  x axis Phi = the one-dimensional hyperparameter to be selected;
  y axis     = the score S_n(Phi), a likelihood.
  Dashed = the large-N limiting objective S_inf (a fixed reference whose
           maximizer is the true optimum Phi*).
  Solid  = the finite-n curve S_n of that round, which sharpens towards S_inf
           as n = N/|S_k| grows.

  Top row (Case 1: improvement, shrink by gamma):
      The initial region contains the optimum. The incumbent improves each
      round, the search region D_k shrinks by gamma, n grows, the curve
      sharpens and the search converges to the optimum.
  Bottom row (Case 2: optimum not contained, expand by psi):
      The initial region does not contain the optimum Phi* (the dashed peak
      lies outside the band). In rounds where no candidate captures the
      optimum and no improvement occurs, the region is expanded by psi until
      it contains the optimum and the incumbent jumps to it.

Output: Results/plots/fig_schematic_search.png
Requires matplotlib only; no CSV. Generate with
`python -m plots.plot_schematic` or by running this file directly.
"""
import numpy as np

from system_models import ROOT

PLOTS = ROOT / "Results" / "plots"

# --- Font sizes (consistent with figures.py) ---
SUP_FS = 20
ROW_FS = 16
PANEL_FS = 15
LABEL_FS = 14
TICK_FS = 11
LEG_FS = 13
ANNO_FS = 13

# --- Colors ---
C_TARGET = "#9aa0a6"   # limiting objective S_inf (large-N limit, reference)
C_CURVE = "#1f77b4"    # S_n of that round (finite n)
C_BAND = "#f2c14e"     # search region D_k
C_CAND = "#d1495b"     # candidate points (kept and discarded are not distinguished)
C_INC = "#c44e00"      # incumbent

STAR = 0.62            # true optimum Phi*
TARGET = dict(center=STAR, width=0.070, amp=1.00)


def _bump(phi, center, width, amp):
    """Schematic likelihood curve, a Gaussian bump.

    A larger width is flatter, standing for the finite-sample bias and variance
    at small n.
    """
    return amp * np.exp(-((phi - center) ** 2) / (2.0 * width ** 2))


def _draw_panel(ax, phi, ytarget, rd, first_col):
    ycur = _bump(phi, **rd["curve"])

    # the limiting objective (reference, large-N limit) faintly in every panel, plus a vertical line at the optimum
    ax.plot(phi, ytarget, ls=(0, (5, 3)), lw=2.0, color=C_TARGET, zorder=2,
            label=r"target $S_\infty(\Phi)$  ($n\to\infty$)")
    ax.axvline(STAR, ls="-", lw=1.0, color=C_TARGET, alpha=0.7, zorder=1)
    # the finite-n curve of that round
    ax.plot(phi, ycur, lw=2.8, color=C_CURVE, zorder=3, label=r"current $S_n(\Phi)$")

    # search region D_k, drawn as a band
    lo, hi = rd["band"]
    ax.axvspan(lo, hi, color=C_BAND, alpha=0.30, zorder=1,
               label=r"search domain $\mathcal{D}_k$")

    # candidate points on the finite-n curve; kept and discarded are not distinguished, and screening is conveyed by halving the number of points each round
    cx = np.array(rd["cands"], dtype=float)
    cy = _bump(cx, **rd["curve"])
    best = int(np.argmax(cy))
    others = [i for i in range(len(cx)) if i != best]
    ax.scatter(cx[others], cy[others], s=88, facecolor=C_CAND, edgecolor="white",
               linewidth=1.2, zorder=5, label="candidate")

    # incumbent (the best candidate)
    bx = cx[best]
    by = cy[best]
    ax.scatter([bx], [by], s=300, marker="*", facecolor=C_INC, edgecolor="white",
               linewidth=1.3, zorder=6, label=r"current best $\widehat{\Phi}$")
    ax.axvline(bx, ls=":", lw=1.6, color=C_INC, zorder=3)

    ax.set_title(rf"{rd['name']}   $\left(n=N/|\mathcal{{S}}_{rd['k']}|\right)$",
                 fontsize=PANEL_FS)
    ax.set_xlabel(r"hyperparameter $\Phi$", fontsize=LABEL_FS)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.12)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    if first_col:
        ax.set_ylabel(r"score $S_n(\Phi)$", fontsize=LABEL_FS)


def make_schematic():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    PLOTS.mkdir(parents=True, exist_ok=True)
    phi = np.linspace(0.0, 1.0, 400)
    ytarget = _bump(phi, **TARGET)

    # more candidates on the left (early rounds, small n) and fewer on the right (late rounds, large n), following a keep rate of 1/2: 8 -> 4 -> 2
    # top row: improvement, shrink by gamma (the initial region contains the optimum)
    top = [
        dict(name="Round 1", k=1, curve=dict(center=0.68, width=0.150, amp=0.82),
             band=(0.10, 0.95),
             cands=[0.14, 0.24, 0.35, 0.46, 0.57, 0.68, 0.80, 0.91]),
        dict(name="Round 2", k=2, curve=dict(center=0.645, width=0.105, amp=0.93),
             band=(0.47, 0.89), cands=[0.52, 0.62, 0.72, 0.84]),
        dict(name="Round 3", k=3, curve=dict(center=0.625, width=0.078, amp=0.99),
             band=(0.52, 0.74), cands=[0.60, 0.66]),
    ]
    # bottom row: optimum not contained, expand by psi (the initial region misses Phi*=0.62 and expands until it captures it)
    bot = [
        dict(name="Round 1", k=1, curve=dict(center=0.62, width=0.080, amp=0.90),
             band=(0.08, 0.28),
             cands=[0.09, 0.12, 0.15, 0.18, 0.20, 0.23, 0.25, 0.27]),
        dict(name="Round 2", k=2, curve=dict(center=0.62, width=0.080, amp=0.94),
             band=(0.02, 0.40), cands=[0.05, 0.13, 0.20, 0.27]),
        dict(name="Round 3", k=3, curve=dict(center=0.62, width=0.078, amp=0.99),
             band=(0.00, 0.76), cands=[0.34, 0.60]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.11, hspace=0.55, wspace=0.12)

    for row in (0, 1):
        rounds = top if row == 0 else bot
        for c, rd in enumerate(rounds):
            _draw_panel(axes[row][c], phi, ytarget, rd, first_col=(c == 0))

    # transition arrows between rounds (top row: shrink by gamma; bottom row: expand by psi)
    arrow_lab = {0: r"shrink $\gamma$", 1: r"expand $\psi$"}
    for row in (0, 1):
        for c in (0, 1):
            a0, a1 = axes[row][c], axes[row][c + 1]
            p0, p1 = a0.get_position(), a1.get_position()
            y = (p0.y0 + p0.y1) / 2.0
            arr = FancyArrowPatch((p0.x1 + 0.004, y), (p1.x0 - 0.004, y),
                                  transform=fig.transFigure, arrowstyle="-|>",
                                  mutation_scale=20, lw=2.0, color="#444444")
            fig.patches.append(arr)
            fig.text((p0.x1 + p1.x0) / 2.0, y + 0.028, arrow_lab[row],
                     ha="center", va="bottom", fontsize=ANNO_FS, color="#444444")

    # row titles, above each row
    def _row_title(row, text):
        y = axes[row][0].get_position().y1 + 0.035
        fig.text(0.525, y, text, ha="center", va="bottom", fontsize=ROW_FS,
                 color="#222222", weight="bold")
    _row_title(0, r"Case 1: current best improves $\Rightarrow$ domain shrinks ($\gamma$)")
    _row_title(1, r"Case 2: initial domain misses the optimum $\Rightarrow$ "
                  r"domain expands ($\psi$) until it is captured")

    # shared legend, with duplicates removed
    handles, labels = [], []
    for row in (0, 1):
        for ax in axes[row]:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=6, fontsize=LEG_FS, framealpha=0.9, handletextpad=0.4,
               columnspacing=1.3)

    fig.suptitle("Proposed search over one hyperparameter (schematic): "
                 "coarse screening at small $n$ to fine comparison at large $n$",
                 fontsize=SUP_FS, y=0.975)

    out = PLOTS / "fig_schematic_search.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    make_schematic()
