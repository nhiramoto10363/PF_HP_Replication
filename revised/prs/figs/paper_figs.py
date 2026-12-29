"""Recreate the score curves in Figure 1."""
from . import OUT, w_cost

TITLE = {"rw": "RandomWalk", "l63s": "Lorenz-63", "l96abs_lpf": "Lorenz-96 |x|, LPF (2)", "l96exp_pff": "Lorenz-96 exp, PFF (2)",
         "modrsw_lpf3": "Shallow water, LPF (3)", "l96abs_lpf5": "Lorenz-96 |x|, LPF (5)", "l96exp_pff5": "Lorenz-96 exp, PFF (5)",
         "modrsw_lpf5": "Shallow water, LPF (5)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w_cost.plot(TITLE, OUT / "fig_cost.png")


if __name__ == "__main__":
    main()
