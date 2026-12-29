"""Select exactly the runs in the revised paper from the experiment grids."""
from . import settings as S
from . import run

PROBLEMS = tuple(p for p in S.W_GRID_PROBLEMS if p != "l63") + tuple(S.W_HIGHD_PROBLEMS)
GROUPS = ("u_grid", "u_main", "u_main_highd", "u_sha_k", "u_sha_k_highd",
          "w_ablation", "w_ablation_swm", "w_bo", "w_bo_highd", "x_main",
          "x_ablation", "x_ablation_swm", "x_sha", "x_sha_swm", "y_gp", "y_gp_swm")
SCREENING = ("rw", "l63s", "l96abs_lpf")
ENKF = ("l63s", "l96abs_lpf", "l96exp_pff")


def configs(group):
    for cfg in run.grid_runs(group):
        if cfg["problem"] not in PROBLEMS or cfg.get("method") == "prs_inc":
            continue
        if group.startswith("w_ablation") and cfg["method"] != S.FIN:
            continue
        yield cfg


def files():
    for group in GROUPS:
        for cfg in configs(group):
            yield f"{group}_gpu/{run.run_id(cfg)}.json"
    for p in SCREENING:
        yield f"a9_direct_{p}.json"
    for p in ENKF:
        yield f"enkf_{p[:3]}_gpu/{p}.json"


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list groups without starting runs")
    parser.add_argument("--group", choices=GROUPS + ("diagnostics",), help="run only one group")
    args = parser.parse_args()
    total = 0
    for group in GROUPS:
        if args.group and group != args.group:
            continue
        runs = list(configs(group))
        print(f"{group}: {len(runs)} runs", flush=True)
        total += len(runs)
        if not args.list:
            run.main(["--backend", "gpu", "--grid", group], runs=runs)
    if args.list:
        print(f"{total} runs, plus diagnostics for early elimination and EnKF comparisons")
        return
    if args.group in (None, "diagnostics"):
        from . import enkf_l63, enkf_l96
        from .figs import a9_direct
        run.BACKEND = "gpu"
        for path in files():
            if path.startswith(("w_ablation_gpu/", "u_grid_gpu/")) and not (run.RESULTS / path).is_file():
                raise FileNotFoundError(f"Run u_grid and w_ablation before diagnostics. Missing {path}")
        for p in SCREENING:
            a9_direct.main(p)
        enkf_l63.run("l63s")
        for p in ENKF[1:]:
            enkf_l96.run(p)


if __name__ == "__main__":
    main()
