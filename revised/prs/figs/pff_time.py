"""Plot style shared by the search cost panels."""
COL = {"prs_pm": "#2a78d6", "prs_inc": "#7a4fc9", "sha_restart": "#eb6834", "bohb": "#1baf7a", "random": "#eda100"}
LAB = {"prs_pm": "PRS (prs_pm)", "prs_inc": "PRS (prs_inc)", "sha_restart": "SHA (restart)", "bohb": "BOHB",
       "random": "Random search"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
