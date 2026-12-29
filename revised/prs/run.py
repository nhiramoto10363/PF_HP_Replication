# -*- coding: utf-8 -*-
"""
1 ランの実行とグリッドの実行
============================
  python -m prs.run --grid existing --list
  python -m prs.run --grid existing --shard 0/4
結果は results/<grid>/<run_id>.json（1 ラン 1 ファイル）。既にあるランはとばす。
既存の結果と host・numba のスレッド数が違えば止まる（結果の混在を防ぐ）。
GPU 版（prs/gpu.py）: --backend gpu。結果は results/<grid>_gpu/ に分ける（CPU とはビット一致しない）。
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

from .engine import Problem, Space, evaluate, run_cost, segment_bounds
from .filters import get_filter
from .models import get_model
from .search.bohb import BOHB
from .search.bo import bo_ei
from .search.bias import prs_bias
from .search.core import prs, random_search, restart_sha, sample_box
from . import settings as S

RESULTS = Path(__file__).resolve().parent / "results"
BACKEND = os.environ.get("PRS_BACKEND", "cpu")      # "cpu" or "gpu"（main の --backend で上書き）


# =====================================================================
# グリッド
# =====================================================================
def grid_runs(name):
    runs = []
    if name == "smoke":
        for prob in ("rw", "l63"):
            for meth in S.METHODS:
                runs.append(dict(kind="search", problem=prob, method=meth, seed=0, T=200))
        runs.append(dict(kind="grid", problem="l63", seed=0, T=200, cfgs=[0, 55]))
    elif name == "existing":
        for prob in S.EXISTING:
            for meth in S.METHODS_V1:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed))
    elif name == "grid_existing":
        for prob in S.EXISTING:
            for seed in S.GRID_SEEDS:
                runs.append(dict(kind="grid", problem=prob, seed=seed))
    elif name == "smoke_v2":
        for prob in ("rw", "l63"):
            for meth in S.METHODS:
                runs.append(dict(kind="search", problem=prob, method=meth, seed=0, T=300, t_score=S.T_SCORE))
    elif name == "existing_v2":
        # v2: スコアは t ≥ T_SCORE から（全手法）。prs_bias を加える
        for prob in S.EXISTING:
            for meth in S.METHODS_V1 + ["prs_bias"]:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE))
    elif name == "grid_existing_v2":
        for prob in S.EXISTING:
            for seed in S.GRID_SEEDS:
                runs.append(dict(kind="grid", problem=prob, seed=seed, t_score=S.T_SCORE))
    elif name == "anytime_v2":
        # コストに対する収束: 各手法の途中の選択（PRS はラウンドごと、random は評価ごと、BOHB は評価のたび）を
        # N 粒子で評価し直す。sha_restart は途中で止められないので予算 k·N·T（k=1,2,5,10）ごとに別に走らせる。
        for prob in S.EXISTING:
            for seed in range(10):
                for meth in S.METHODS_V1:
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
                for k in (1, 2, 5):
                    runs.append(dict(kind="search", problem=prob, method="sha_restart", seed=seed,
                                     t_score=S.T_SCORE, anytime=True, budget_rounds=k))
    elif name == "edge_v2":
        # 初期値が遠い場合: prs と prs_edge を、遠い初期の箱から（RW・L96, 2 か所）。
        # あわせて prs_edge を全域の箱から（3 問題）走らせ、anytime_v2 の prs と比べる。
        for prob, starts in S.FAR_STARTS.items():
            for st in starts:
                for meth in ("prs", "prs_edge"):
                    for seed in range(10):
                        runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                         anytime=True, start=list(st), start_width=S.FAR_WIDTH))
        for prob in S.EXISTING:
            for seed in range(10):
                runs.append(dict(kind="search", problem=prob, method="prs_edge", seed=seed, t_score=S.T_SCORE,
                                 anytime=True))
    elif name == "ablation_edge_v2":
        # 主手法 prs_edge のアブレーション（全域の箱から, anytime_v2 と同じ記録）
        for prob in S.EXISTING:
            for meth in S.EDGE_ABLATIONS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "grid_lpf":
        # LPF のスコアの曲面（N と N/8）。N/8 は PRS の最初の区間の粒子数（N/M）に近い
        for prob in S.LPF:
            for frac in (1, 8):
                for seed in S.GRID_SEEDS:
                    runs.append(dict(kind="grid", problem=prob, seed=seed, n_div=frac, t_score=S.T_SCORE))
    elif name == "lpf_v2":
        # LPF + PRS（主手法 prs_edge）とベースライン。anytime つき
        for prob in S.LPF:
            for meth in ("prs_edge", "sha_restart", "random", "bohb"):
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "lpf_fix_v2":
        # LPF で prs_edge が σ_obs の大きい側に偏る対策: M=4、最後の判定の数え直し、その両方
        for prob in S.LPF:
            for meth in S.FIX_METHODS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "fix_existing_v2":
        # 同じ対策を既存の 3 問題で（悪くならないかの確認, M=4 は L96 以外では M=16 → 4）
        for prob in S.EXISTING:
            for meth in S.FIX_METHODS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "polish_v2":
        # 仕上げ段階つき PRSを 4 問題で。比較は prs_edge_M4_rc（fix_existing_v2・lpf_fix_v2）と同じ seed
        for prob in list(S.EXISTING) + list(S.LPF):
            for meth in S.POLISH_METHODS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "ablation_pol_v2":
        # 主手法 prs_pol のアブレーション（4 問題）
        for prob in list(S.EXISTING) + list(S.LPF):
            for meth in S.POL_ABLATIONS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "edge_pol_v2":
        # 初期値が遠い場合を prs_pol で（edge_v2 と同じ初期の箱）
        for prob, starts in S.FAR_STARTS.items():
            for st in starts:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method="prs_pol", seed=seed, t_score=S.T_SCORE,
                                     anytime=True, start=list(st), start_width=S.FAR_WIDTH))
    elif name in ("pm_v2", "pmf_v2"):     # pmf_*: ラウンド間の比較の区間を揃えた後。pm_* は修正前の結果
        # 主手法 prs_pm（= prs_pol + 箱が動いている間は既定の M）を 4 問題で
        for prob in list(S.EXISTING) + list(S.LPF):
            for seed in range(10):
                runs.append(dict(kind="search", problem=prob, method="prs_pm", seed=seed, t_score=S.T_SCORE,
                                 anytime=True))
    elif name in ("ablation_pm_v2", "ablation_pmf_v2"):
        # prs_pm のアブレーション（4 問題）。「動いている間の M なし」= prs_pol（polish_v2）、仕上げなし = prs_pm_noPolish
        for prob in list(S.EXISTING) + list(S.LPF):
            for meth in S.PM_ABLATIONS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name in ("edge_pm_v2", "edge_pmf_v2"):
        # 初期値が遠い場合を prs_pm で（edge_v2 と同じ初期の箱）
        for prob, starts in S.FAR_STARTS.items():
            for st in starts:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method="prs_pm", seed=seed, t_score=S.T_SCORE,
                                     anytime=True, start=list(st), start_width=S.FAR_WIDTH))
    elif name == "inc_v2":
        # 主手法 prs_inc（incumbent を候補に入れる）を 4 問題で
        for prob in list(S.EXISTING) + list(S.LPF):
            for seed in range(10):
                runs.append(dict(kind="search", problem=prob, method="prs_inc", seed=seed, t_score=S.T_SCORE,
                                 anytime=True))
    elif name == "ablation_inc_v2":
        for prob in list(S.EXISTING) + list(S.LPF):
            for meth in S.INC_ABLATIONS:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "edge_inc_v2":
        for prob, starts in S.FAR_STARTS.items():
            for st in starts:
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method="prs_inc", seed=seed, t_score=S.T_SCORE,
                                     anytime=True, start=list(st), start_width=S.FAR_WIDTH))
    elif name == "stall_v2":
        # 改善しないラウンドの箱の更新: prs・prs_edge と、それに stall_rule を加えたもの。
        # 機械をまたぐとビット一致しないので、比べる prs・prs_edge も同じ機械で走らせる
        for prob in ("l96", "l63", "rw"):                 # L96 を先に（ローカルで確かめるため）
            for meth in ("prs_st", "prs", "prs_edge_st", "prs_edge"):
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "stall_rc_v2":
        # stall_rule と数え直しの組み合わせ。比べる prs_rc・prs_edge_rc も同じ機械で
        for prob in ("l96", "l63", "rw"):
            for meth in ("prs_rc_st", "prs_rc", "prs_edge_rc_st", "prs_edge_rc"):
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "grid_pff":
        # PFF のスコアの曲面（N と、PRS の最初の区間に近い N/4・N/9）。粒子数で最適点が動くかも見る
        for prob in S.PFF:
            for frac in (1, 4, 9):
                for seed in S.GRID_SEEDS:
                    runs.append(dict(kind="grid", problem=prob, seed=seed, n_div=frac, t_score=S.T_SCORE))
    elif name == "grid_swm":
        # modRSW のスコアの曲面（N と N/4・N/9）。粒子数で最適点が動くかを見る
        for prob in ("modrsw",):
            for frac in (1, 4, 9):
                for seed in S.GRID_SEEDS:
                    runs.append(dict(kind="grid", problem=prob, seed=seed, n_div=frac, t_score=S.T_SCORE))
    elif name == "grid_swm_lpf":
        # modRSW + 局所化 PF のスコアの曲面（γa × log10 α, N と N/4・N/9）
        for frac in (1, 4, 9):
            for seed in S.GRID_SEEDS:
                runs.append(dict(kind="grid", problem="modrsw_lpf", seed=seed, n_div=frac, t_score=S.T_SCORE))
    elif name == "swm_lpf3_v2":
        # modRSW + LPF で γa・κ・log10 α を同時に調整。PRS（prs_pm・prs_inc）とベースライン
        for meth in ("prs_pm", "prs_inc", "sha_restart", "random", "bohb"):
            for seed in range(10):
                runs.append(dict(kind="search", problem="modrsw_lpf3", method=meth, seed=seed, t_score=S.T_SCORE,
                                 anytime=True))
    elif name == "smoke_swm_lpf3":
        for meth in ("prs_pm", "prs_inc", "sha_restart", "random", "bohb"):
            runs.append(dict(kind="search", problem="modrsw_lpf3", method=meth, seed=0, T=150, t_score=S.T_SCORE,
                             anytime=True))
    elif name == "pff_v2":
        # PFF + PRS（prs_pm・prs_inc を両方残す）とベースライン。予算は計算時間
        for prob in S.PFF:
            for meth in ("prs_pm", "prs_inc", "sha_restart", "random", "bohb"):
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "pff_polish_v2":
        # 仕上げ段階の見直し。比べるのは pff_v2 の prs_pm・prs_inc（同じ seed）
        for prob in S.PFF:
            for meth in ("prs_pm_p3", "prs_pm_nd2", "prs_inc_p3", "prs_inc_nd2"):
                for seed in range(10):
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "pff_sha_k":
        # sha_restart は途中で止められないので、予算 k × (N 粒子・全時刻 1 回の計算時間), k=1,2,5 を別に走らせる（k=10 は pff_v2）
        for prob in S.PFF:
            for seed in range(10):
                for k in (1, 2, 5):
                    runs.append(dict(kind="search", problem=prob, method="sha_restart", seed=seed,
                                     t_score=S.T_SCORE, anytime=True, budget_rounds=k))
    elif name == "grid_fidelity":
        # 粒子数による最適点のずれ（偏り）の事前確認: n = N/16, ..., N のグリッド（区間ごとの累積スコアも保存）
        for prob in ("l63", "l96"):
            for frac in (16, 8, 4, 2, 1):
                for seed in S.GRID_SEEDS:
                    runs.append(dict(kind="grid", problem=prob, seed=seed, n_div=frac))
    # ---- 統一実行（RTX 3090）。安い問題から順に並べる（shard は j % NP なので重い問題も分かれる）----
    elif name == "u_smoke":
        for prob in S.U_PROBLEMS:
            for meth in S.U_METHODS:
                runs.append(dict(kind="search", problem=prob, method=meth, seed=0, T=120, t_score=S.T_SCORE,
                                 anytime=True))
    elif name == "u_grid":
        # グリッドを N と N/M（PRS の最初の区間の粒子数）で（順位の変化 ・基準の最良点）
        for prob in S.U_GRID_PROBLEMS:
            for frac in (1, S.PROBLEMS[prob]["M"]):
                for seed in S.GRID_SEEDS:
                    runs.append(dict(kind="grid", problem=prob, seed=seed, n_div=frac, t_score=S.T_SCORE))
    elif name in ("u_main", "u_main_highd"):
        probs = S.U_GRID_PROBLEMS if name == "u_main" else S.U_HIGHD_PROBLEMS
        for prob in probs:
            for meth in S.U_METHODS:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name in ("u_sha_k", "u_sha_k_highd"):
        probs = S.U_GRID_PROBLEMS if name == "u_sha_k" else S.U_HIGHD_PROBLEMS
        for prob in probs:
            for seed in S.U_SEEDS:
                for k in S.U_SHA_K:
                    runs.append(dict(kind="search", problem=prob, method="sha_restart", seed=seed,
                                     t_score=S.T_SCORE, anytime=True, budget_rounds=k))
    elif name == "u_ablation":
        for prob in S.U_ABL_PROBLEMS:
            for meth in S.INC_ABLATIONS:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "u_edge":
        # 初期値が遠い場合（RW・L96 の 2 か所ずつ, edge_inc_v2 と同じ）
        for prob, starts in S.FAR_STARTS.items():
            for st in starts:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method="prs_inc", seed=seed, t_score=S.T_SCORE,
                                     anytime=True, start=list(st), start_width=S.FAR_WIDTH))
    # ---- 簡素化した主手法でのやり直し。ベースライン（sha_restart・bohb・random）は u_* の結果を使う ----
    elif name == "w_smoke":
        for prob in S.W_GRID_PROBLEMS + S.W_HIGHD_PROBLEMS:
            for meth in ["prs_main"] + S.W_BO:
                runs.append(dict(kind="search", problem=prob, method=meth, seed=0, T=120, t_score=S.T_SCORE,
                                 anytime=True))
        for meth in S.MAIN_ABLATIONS:
            runs.append(dict(kind="search", problem="rw", method=meth, seed=0, T=120, t_score=S.T_SCORE, anytime=True))
    elif name in ("w_main", "w_main_highd", "w_bo", "w_bo_highd"):
        probs = S.W_HIGHD_PROBLEMS if name.endswith("highd") else S.W_GRID_PROBLEMS
        for prob in probs:
            for meth in (["prs_main"] if name.startswith("w_main") else S.W_BO):
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name in ("w_ablation", "w_ablation_swm"):
        for prob in (S.W_ABL_PROBLEMS if name == "w_ablation" else S.W_ABL_SWM_PROBLEMS):
            for meth in S.MAIN_ABLATIONS:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "w_edge":
        for prob, starts in S.W_FAR_STARTS.items():
            for st in starts:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method="prs_main", seed=seed, t_score=S.T_SCORE,
                                     anytime=True, start=list(st), start_width=S.FAR_WIDTH))
    # ---- 持ち越しを外した主手法（prs_main_noInc）と、候補数を予算に比例させた SHA ----
    elif name == "x_smoke":
        for prob in S.W_GRID_PROBLEMS + S.W_HIGHD_PROBLEMS:
            runs.append(dict(kind="search", problem=prob, method="sha_wide", seed=0, T=120, t_score=S.T_SCORE,
                             anytime=True, budget_rounds=10))
        for meth in S.FIN_ABLATIONS:
            runs.append(dict(kind="search", problem="rw", method=meth, seed=0, T=120, t_score=S.T_SCORE, anytime=True))
    elif name == "x_main":
        for prob in S.X_MAIN_PROBLEMS:
            for seed in S.U_SEEDS:
                runs.append(dict(kind="search", problem=prob, method=S.FIN, seed=seed, t_score=S.T_SCORE, anytime=True))
    elif name in ("x_ablation", "x_ablation_swm"):
        for prob in (S.W_ABL_PROBLEMS if name == "x_ablation" else S.W_ABL_SWM_PROBLEMS):
            for meth in S.FIN_ABLATIONS:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method=meth, seed=seed, t_score=S.T_SCORE,
                                     anytime=True))
    elif name == "x_edge":
        for prob, starts in S.W_FAR_STARTS.items():
            for st in starts:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method=S.FIN, seed=seed, t_score=S.T_SCORE,
                                     anytime=True, start=list(st), start_width=S.FAR_WIDTH))
    elif name in ("x_sha", "x_sha_swm"):
        for prob in (S.X_SHA_PROBLEMS if name == "x_sha" else S.X_SHA_SWM_PROBLEMS):
            for k in S.X_SHA_K:
                for seed in S.U_SEEDS:
                    runs.append(dict(kind="search", problem=prob, method="sha_wide", seed=seed, t_score=S.T_SCORE,
                                     anytime=True, budget_rounds=k))
    # ---- γ・ψ の感度（主手法 = prs_main_noInc）。既定 (γ, ψ) = (0.5, 1.2) は既存の結果を使う ----
    elif name in ("y_smoke", "y_gp", "y_gp_swm"):
        if name == "y_smoke":
            runs.append(dict(kind="search", problem="rw", method=S.FIN, seed=0, T=120, t_score=S.T_SCORE, anytime=True,
                             gamma=0.3, psi=1.5))
        else:
            probs, pairs = (S.W_ABL_PROBLEMS, S.Y_GP) if name == "y_gp" else (S.W_ABL_SWM_PROBLEMS, S.Y_GP_SWM)
            for prob in probs:
                for g, ps in pairs:
                    for seed in S.U_SEEDS:
                        runs.append(dict(kind="search", problem=prob, method=S.FIN, seed=seed, t_score=S.T_SCORE,
                                         anytime=True, gamma=g, psi=ps))
    # ---- EnKF のパラメータの探索（付録用） ----
    elif name in ("z_smoke", "z_enkf", "z_lin_smoke", "z_lin"):
        sm = name.endswith("smoke")
        for prob in (S.Z_LIN_PROBLEMS if name.startswith("z_lin") else S.Z_PROBLEMS):
            for seed in ([0] if sm else S.U_SEEDS):
                kw = dict(kind="search", problem=prob, seed=seed, t_score=S.T_SCORE, anytime=True, **(dict(T=120) if sm else {}))
                for meth in S.Z_METHODS:
                    runs.append(dict(kw, method=meth))
                for k in ((2,) if sm else S.U_SHA_K):
                    runs.append(dict(kw, method="sha_restart", budget_rounds=k))
                for k in ((10,) if sm else S.X_SHA_K):
                    runs.append(dict(kw, method="sha_wide", budget_rounds=k))
    else:
        raise KeyError(name)
    return runs


def run_id(cfg):
    keys = sorted(cfg)
    s = json.dumps({k: cfg[k] for k in keys}, sort_keys=True, default=str)
    tag = "_".join(str(cfg[k]) for k in ("kind", "problem", "method", "seed") if k in cfg)
    return f"{tag}_{hashlib.sha1(s.encode()).hexdigest()[:8]}"


# =====================================================================
# 1 ラン
# =====================================================================
def make_problem(pname, seed, T=None, t_score=0):
    st = S.PROBLEMS[pname]
    m = get_model(st["model"], **st.get("model_kw", {}))
    sp = Space(tuple(st.get("names", m.param_names)), np.array(st["lo"], float), np.array(st["hi"], float))
    f = get_filter(st["filter"], m, gpu=(BACKEND == "gpu"), **st.get("filter_kw", {}))
    return Problem(m, f, sp, st["N"], seed=seed, T=T, t_score=t_score), st


def _final_eval(prob, phi):
    ev = evaluate(prob, np.tile(phi, (S.EVAL_REPS, 1)), prob.N, 9000, np.arange(S.EVAL_REPS), crn=False)
    return dict(eval_score=ev["score"].tolist(), eval_rmse=ev["rmse"].tolist())


def _final_eval_many(prob, phis, batch=50):
    """_final_eval を複数の点でまとめて（GPU 用）。乱数のキーは候補番号 0..EVAL_REPS-1 だけで決まるので、
    点ごとに _final_eval を呼ぶのと同じ値になる。"""
    R_ = S.EVAL_REPS
    phi = np.repeat(np.atleast_2d(np.asarray(phis, float)), R_, axis=0)
    ev = evaluate(prob, phi, prob.N, 9000, np.tile(np.arange(R_), len(phis)), crn=False, batch=batch)
    return [dict(eval_score=ev["score"][k * R_:(k + 1) * R_].tolist(), eval_rmse=ev["rmse"][k * R_:(k + 1) * R_].tolist())
            for k in range(len(phis))]


def run_search(cfg):
    prob, st = make_problem(cfg["problem"], cfg["seed"], cfg.get("T"), cfg.get("t_score", 0))
    sp = prob.space
    meth = dict(S.METHODS[cfg["method"]])
    kind = meth.pop("kind")
    budget = cfg.get("budget_rounds", S.K_ROUNDS) * run_cost(prob, 1, prob.N, prob.T)   # 線形コストなら K·N·T
    timed = getattr(prob.filter, "step_cost", None) is not None                          # 計算時間で数える問題（PFF）
    evaluate(prob, ((sp.lo + sp.hi) / 2)[None, :], 4, 0, [0], crn=False, t1=2)   # JIT のコンパイルを経過秒から除く
    t0 = time.perf_counter()
    span = sp.hi - sp.lo
    if cfg.get("start") is not None:
        c0, w0 = sp.lo + np.asarray(cfg["start"], float) * span, cfg["start_width"] * span
    else:
        c0, w0 = (sp.lo + sp.hi) / 2, span
    if kind == "prs":
        if meth.pop("move", False):
            meth["M_move"] = st["M"]                  # 箱が動いている間は問題の既定の M（16 または 9）
        r = prs(prob, c0, w0, M=meth.pop("M", st["M"]), K=S.K_ROUNDS, eta=S.ETA,
                gamma=cfg.get("gamma", S.GAMMA), psi=cfg.get("psi", S.PSI), budget=budget if timed else None, **meth)
        extra = dict(history=[dict(round=h["round"], lo=h["lo"].tolist(), hi=h["hi"].tolist(),
                                   phi=h["phi"].tolist(), score=np.asarray(h["score"]).tolist(),
                                   winner=h["winner"], improved=h["improved"],
                                   inc_phi=h["inc_phi"].tolist(), inc_score=h["inc_score"],
                                   elim_t=None if h["elim_t"] is None else np.asarray(h["elim_t"]).tolist(),
                                   at_edge=h.get("at_edge", False), polish=h.get("polish", False),
                                   M=h.get("M"), lead=h.get("lead"), stall_expand=h.get("stall_expand"),
                                   top_u=None if h.get("top_u") is None else np.asarray(h["top_u"]).tolist())
                              for h in r["history"]])
        cum = np.cumsum([h["cost"] for h in r["history"]])
        trace = [(int(c), h["wall"], h["inc_phi"]) for c, h in zip(cum, r["history"])]
    elif kind == "prs_bias":
        r = prs_bias(prob, (sp.lo + sp.hi) / 2, sp.hi - sp.lo, M=st["M"], K=S.K_ROUNDS, eta=S.ETA,
                     gamma=S.GAMMA, psi=S.PSI, **meth)
        extra = dict(history=[dict(round=h["round"], lo=h["lo"].tolist(), hi=h["hi"].tolist(),
                                   phi=h["phi"].tolist(), score=np.asarray(h["score"]).tolist(),
                                   winner=h["winner"], improved=h["improved"],
                                   inc_phi=h["inc_phi"].tolist(), inc_score=h["inc_score"],
                                   elim_t=np.asarray(h["elim_t"]).tolist(),
                                   pred=None if h["pred"] is None else h["pred"].tolist(), n_fit=h["n_fit"],
                                   beta=None if h["beta"] is None else h["beta"].tolist(),
                                   beta_se=None if h["beta_se"] is None else h["beta_se"].tolist(),
                                   sig=h["sig"], local=h["local"])
                              for h in r["history"]],
                     final=(dict(done=True, cands=r["final"]["cands"].tolist(),
                                 score=r["final"]["score"].tolist(), chosen=r["final"]["chosen"])
                            if r["final"]["done"] else dict(done=False)))
    elif kind == "sha_restart":
        rng = np.random.default_rng([prob.seed, 4000])
        wide = cfg.get("budget_rounds", S.K_ROUNDS) if meth.get("wide") else 1
        phi = sample_box(sp.lo, sp.hi, meth["M"] * wide, rng, "random")
        rr = restart_sha(prob, phi, 0, eta=S.ETA, crn=False, budget=budget, wide=wide)
        r = dict(phi=phi[rr["winner"]], score=float(rr["score"][rr["winner"]]), cost=rr["cost"])
        extra = dict(rungs=rr["rungs"], all_phi=phi.tolist(), all_score=rr["score"].tolist())
        trace = [(int(rr["cost"]), time.perf_counter() - t0, r["phi"])]
    elif kind == "random":
        rr = random_search(prob, S.K_ROUNDS)
        r = rr
        extra = dict(all_phi=rr["all_phi"].tolist(), all_score=rr["all_score"].tolist())
        sc, wall = np.asarray(rr["all_score"]), time.perf_counter() - t0      # 一括評価なので経過秒は評価数に比例とみなす
        trace = [(int(rr["cost"] * (j + 1) // len(sc)), wall * (j + 1) / len(sc), rr["all_phi"][int(np.argmax(sc[:j + 1]))])
                 for j in range(len(sc))]
    elif kind == "bohb":
        rr = BOHB(prob, budget=budget, **meth).run()
        r = rr
        extra = dict(n_eval=rr["n_eval"], n_sel=rr.get("n_sel"), log=rr["log"])
        trace = [(c, w, u) for c, w, u, _ in rr["trace"]]
        extra["trace_n"] = [nb for *_, nb in rr["trace"]]
    elif kind == "bo":
        rr = bo_ei(prob, budget, **meth)
        r = rr
        extra = dict(n=rr["n"], n_eval=rr["n_eval"], n_init=rr["n_init"], all_phi=rr["all_phi"].tolist(),
                     all_score=rr["all_score"].tolist(), hyp=rr["hyp"])
        trace = [(int(c), w, u) for c, w, u in rr["trace"]]
    else:
        raise KeyError(kind)
    out = dict(phi=np.asarray(r["phi"]).tolist(), search_score=float(r["score"]),
               cost=int(r["cost"]), budget=int(budget), **extra)
    search_seconds = time.perf_counter() - t0
    out.update(_final_eval(prob, np.asarray(r["phi"])))
    if cfg.get("anytime"):
        # 途中の選択を最終評価と同じ方法で評価する（同じ点は 1 回だけ）
        cache = {}
        rows = []
        if getattr(prob.filter, "gpu", False):          # GPU: 異なる点をまとめて 1 回で評価する（値は同じ）
            uniq = {}
            for _, _, ph in trace:
                ph = np.asarray(ph, float)
                uniq.setdefault(tuple(np.round(ph, 12)), ph)
            uk = list(uniq)
            cache = dict(zip(uk, _final_eval_many(prob, [uniq[k] for k in uk]))) if uk else {}
        for c, w, ph in trace:
            ph = np.asarray(ph, float)
            key = tuple(np.round(ph, 12))
            if key not in cache:
                cache[key] = _final_eval(prob, ph)
            rows.append(dict(cost=int(c), wall=float(w), phi=ph.tolist(), **cache[key]))
        out.update(search_seconds=search_seconds, trace=rows)
    return out


def run_grid_ref(cfg):
    prob, st = make_problem(cfg["problem"], cfg["seed"], cfg.get("T"), cfg.get("t_score", 0))
    g1, g2 = st["grid"]
    phi = np.array([(a, b) for a in g1 for b in g2])
    ids = np.arange(len(phi)) if cfg.get("cfgs") is None else np.asarray(cfg["cfgs"])
    n = prob.N // cfg.get("n_div", 1)
    ck = [b for _, b in segment_bounds(prob.T, 4, prob.t_score)][:-1]   # PRS の区間の境目（M=16 の 5 等分）
    ev = evaluate(prob, phi[ids], n, 500, ids, crn=False, batch=50 if getattr(prob.filter, "gpu", False) else 10,
                  checkpoints=ck)
    return dict(cfg=ids.tolist(), phi=phi[ids].tolist(), n=int(n), score=ev["score"].tolist(),
                rmse=ev["rmse"].tolist(), checkpoints=ck, cum=ev["cum"].tolist(), cost=int(ev["cost"]))


def run_one(cfg):
    import numba
    t0 = time.time()
    res = run_search(cfg) if cfg["kind"] == "search" else run_grid_ref(cfg)
    res.update(cfg=cfg, host=socket.gethostname(), numba_threads=numba.get_num_threads(),
               numba=numba.__version__, numpy=np.__version__, seconds=time.time() - t0, backend=BACKEND)
    if BACKEND == "gpu":
        from .gpu import device_name
        res["gpu"] = device_name()
    return res


# =====================================================================
# CLI
# =====================================================================
def _check_mixing(outdir, host, threads):
    for f in outdir.glob("*.json"):
        r = json.loads(f.read_text())
        if r.get("backend", "cpu") != BACKEND:
            sys.exit(f"{outdir} に別の backend（{r.get('backend', 'cpu')}）の結果があります")
        if BACKEND == "gpu":                      # GPU 版は CPU のスレッド数によらない
            if r.get("host") != host:
                sys.exit(f"{outdir} に別の環境の結果があります（{r.get('host')}）")
            continue
        if r.get("host") != host or r.get("numba_threads") != threads:
            sys.exit(f"{outdir} に別の環境の結果があります（{r.get('host')}, {r.get('numba_threads')} スレッド）: 退避してから実行してください")


def main(argv=None, *, runs=None):
    import numba
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default=None)
    a = ap.parse_args(argv)
    global BACKEND
    if a.backend is not None:
        BACKEND = a.backend
    sfx = "_gpu" if BACKEND == "gpu" else ""
    if runs is None:
        runs = grid_runs(a.grid)
    i, n = map(int, a.shard.split("/"))
    mine = [c for j, c in enumerate(runs) if j % n == i]
    outdir = RESULTS / (a.grid + sfx)
    if a.list:
        for c in mine:
            print(run_id(c), "done" if (outdir / f"{run_id(c)}.json").exists() else "")
        print(f"{len(mine)} runs (of {len(runs)})")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    host, threads = socket.gethostname(), numba.get_num_threads()
    _check_mixing(outdir, host, threads)
    for c in mine:
        f = outdir / f"{run_id(c)}.json"
        if f.exists():
            continue
        res = run_one(c)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        os.replace(tmp, f)
        print(f"{run_id(c)}  {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
