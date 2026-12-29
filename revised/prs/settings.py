"""Model and search settings. FIN identifies PRS in the revised paper.
The list of runs used for the numerical results is in prs.paper.
"""
import numpy as np

K_ROUNDS = 10
GAMMA, PSI, ETA = 0.5, 1.2, 0.5
EVAL_REPS = 5            # 選ばれた設定を N 粒子で評価し直す回数（選択も seed 平均で評価）
GRID_SEEDS = [0, 1, 2, 3, 4]
T_SCORE = 100            # v2: スコアを数え始める時刻（立ち上がりを除く。L63 の立ち上がりは最初の 50 ステップ）


def _grid(lo, hi, n=10):
    return np.round(np.linspace(lo, hi, n), 6)


EXISTING = {
    "rw":  dict(model="rw",  filter="bootstrap", N=2048, M=16,
                lo=(0.05, 0.05), hi=(0.50, 0.50), grid=(_grid(0.05, 0.50), _grid(0.05, 0.50))),
    "l63": dict(model="l63", filter="bootstrap", N=5000, M=16,
                lo=(0.1, 0.5), hi=(1.0, 1.4), grid=(_grid(0.1, 1.0), _grid(0.5, 1.4))),
    "l96": dict(model="l96", filter="bootstrap", N=9000, M=9,
                lo=(0.1, 1.0), hi=(1.0, 3.5), grid=(_grid(0.1, 1.0), _grid(1.0, 3.5))),
}

EDGE_FRAC = 0.25         # prs_edge: 箱の端とみなす幅の割合
# 初期値が遠い場合: 初期の箱の中心（全域を [0,1]^2 に正規化した座標）と幅（全域の割合）。
# 中心は {0.1, 0.9}^2 のうちグリッド最良から（最大値ノルムで）遠い 2 つ。
FAR_STARTS = {"rw": [(0.9, 0.9), (0.9, 0.1)], "l96": [(0.1, 0.1), (0.9, 0.1)]}
FAR_WIDTH = 0.2
EDGE_ABLATIONS = ["prs_edge_noSH", "prs_edge_noCont", "prs_edge_noCRN"]

# LPF（局所化 PF, filters.LocalPF）を既存の問題で確かめる。jit・alpha は固定（探索しない）
LPF = {
    "l96_lpf": dict(model="l96", filter="lpf", filter_kw=dict(n_loc=4, overlap=2, ess_frac=0.8, jit=0.1, alpha=0.5),
                    N=1000, M=9, lo=(0.1, 1.0), hi=(1.0, 3.5), grid=(_grid(0.1, 1.0), _grid(1.0, 3.5))),
}
# particle flow filter（filters.PFF, Hu & van Leeuwen 2021）を L96 の非線形観測 y = exp(x/6) + N(0, 0.1²)（Data/Lorenz96_exp）で。
# 調整するのは flow のパラメータ: log10 カーネル幅 α と log10 疑似時間の刻みの初期値 Δs0（反復 50 回は固定）。σ_sys・σ_obs は真値、r_in=4。
# 予算は計算時間（CPU 1 スレッドで測った 1 候補 1 時刻の時間 µs = 85.1 n + 10.8 n², n_iter=50, 相対誤差 2% 以内）で数える。
PFF_COST = (0.0, 85.09, 10.79)
PFF = {
    "l96exp_pff": dict(model="l96exp", filter="pff", names=("log_alpha", "log_ds"),
                       filter_kw=dict(sys=0.3, obs=0.1, r_in=4.0, n_iter=50, cost=PFF_COST),
                       N=100, M=9, lo=(-2.0, -3.5), hi=(2.0, -0.5),
                       grid=(_grid(-2.0, 2.0), _grid(-3.5, -0.5))),
}
# 浅水方程式（modRSW, Kent+ 2017・GMD 2022 の設定）。真値 nx=400・予報 nx=200（解像度の違い = モデル誤差）。
# 調整するのは γa（モデル誤差 N(0, γa² diag Q) の倍率, GMD の加法インフレーション）と κ（同化側の観測誤差の倍率, 真値 1）。
SWM = {
    "modrsw": dict(model="modrsw", filter="bootstrap", N=1000, M=9,
                   lo=(0.0, 1.0), hi=(1.0, 5.0), grid=(_grid(0.0, 1.0), _grid(1.0, 5.0))),
    # 局所化 PF（Crisan & Fausti 2025 型, filters.LocalPF を 1 点 3 変数に一般化）。調整するのは γa と局所化の強さ log10 α
    # （ブロック外の観測の重み exp(−α·距離[格子点])）。κ = 1（真の観測誤差）、ブロック 10 個（20 点 = 50 km）・重なり 2 点、
    # jitter = 0.1 × Q の標準偏差（r には加えない）。GPU 版 LPF の粒子数の上限 1024 → N = 1000。
    "modrsw_lpf": dict(model="modrsw", filter="lpf", names=("sys", "log_alpha"),
                       filter_kw=dict(n_loc=10, overlap=2, ess_frac=0.8, jit=0.1, obs=1.0, log_alpha=True, alpha=1.0),
                       N=1000, M=9, lo=(0.0, -2.0), hi=(1.6, 1.5), grid=(_grid(0.0, 1.6), _grid(-2.0, 1.5))),
    # 3 つを同時に調整する: γa・κ・log10 α。modrsw_lpf のグリッドで κ = 1 に固定すると
    # ブートストラップ（κ ≈ 3.2 が最良）に大きく負けたため。範囲は 2 つのグリッドの結果から（γa ≥ 1.2 はどちらでも悪い）。
    # 次元が 3 なので候補数は M = 16（2 次元の問題の 9 より多く）。グリッドは 10³ 点が重いので持たない。
    "modrsw_lpf3": dict(model="modrsw", filter="lpf", names=("sys", "obs", "log_alpha"),
                        filter_kw=dict(n_loc=10, overlap=2, ess_frac=0.8, jit=0.1, log_alpha=True, alpha=1.0),
                        N=1000, M=16, lo=(0.0, 1.0, -2.0), hi=(1.2, 5.0, 1.5)),
}
# 統一実行で追加
# L96 の主実験: |x| 観測を全 40 成分（Data/Lorenz96_abs, σ_o = 1, 初期は真値 + N(0, 2I)）+ LPF。bootstrap は n = 30000 でも追跡できない
# （RMSE 4.8〜6.7, 気候値 4.7）、LPF は n = 1000 で RMSE 1.9〜2.3。σ_obs の範囲は 4.0 まで広げる（A11, 最良は 1.5 付近で内部）。
# GPU 版 LPF の粒子数の上限 1024 → N = 1000。ブロック 8 個（5 成分）・重なり 2。
LPF.update({
    "l96abs_lpf": dict(model="l96abs", model_kw=dict(obs_stride=1), filter="lpf",
                       filter_kw=dict(n_loc=8, overlap=2, ess_frac=0.8, jit=0.1, alpha=0.5),
                       N=1000, M=9, lo=(0.1, 0.5), hi=(1.0, 4.0), grid=(_grid(0.1, 1.0), _grid(0.5, 4.0))),
    # 5 次元（A7）: ノイズ 2 つ + LPF の jitter・局所化の強さ log10 α・温度づけの目標 ESS / n
    "l96abs_lpf5": dict(model="l96abs", model_kw=dict(obs_stride=1), filter="lpf",
                        names=("sys", "obs", "jit", "log_alpha", "ess_frac"),
                        filter_kw=dict(n_loc=8, overlap=2, ess_frac=0.8, jit=0.1, log_alpha=True, alpha=0.5),
                        N=1000, M=16, lo=(0.1, 0.5, 0.0, -2.0, 0.3), hi=(1.0, 4.0, 0.5, 1.0, 0.95)),
})
PFF.update({
    # 5 次元（A7）: flow の 3 つ（log10 α, log10 Δs0, 局所化半径 r_in）+ ノイズ 2 つ（真値 σ_sys = 0.3, σ_obs = 0.1）
    "l96exp_pff5": dict(model="l96exp", filter="pff", names=("log_alpha", "log_ds", "r_in", "sys", "obs"),
                        filter_kw=dict(r_in=4.0, n_iter=50, cost=PFF_COST),
                        N=100, M=16, lo=(-2.0, -3.5, 1.0, 0.1, 0.05), hi=(2.0, -0.5, 10.0, 1.0, 0.4)),
})
SWM.update({
    # 5 次元（A7）: modrsw_lpf3 + jitter（Q の標準偏差の倍率）+ 目標 ESS / n
    "modrsw_lpf5": dict(model="modrsw", filter="lpf", names=("sys", "obs", "log_alpha", "jit", "ess_frac"),
                        filter_kw=dict(n_loc=10, overlap=2, ess_frac=0.8, jit=0.1, log_alpha=True, alpha=1.0),
                        N=1000, M=16, lo=(0.0, 1.0, -2.0, 0.0, 0.3), hi=(1.2, 5.0, 1.5, 0.5, 0.95)),
})
# L63 の主実験: RMPF 論文と同じ設定・データ（Data/Lorenz63_sparse）。
# 20 小ステップ（Δt = 0.01）ごとに全成分を観測（σ_o = 1）、真値はノイズなし、初期は N(y_0, 2²I)。
# PF が EnKF に勝つ（N ≥ 2048 で RMSE 0.285 対 調整済み EnKF 0.40）、かつ最良の σ_sys が N とともに小さくなり、そのすぐ下で
# スコアが崩れる（N と N/M で順位が変わる, ）。σ_sys は log10 で探索する（engine.Problem.params の log_ 変換）。
L63S = {
    "l63s": dict(model="l63s", filter="bootstrap", names=("log_sys", "obs"), N=4096, M=16,
                 lo=(-4.0, 0.5), hi=(-1.0, 2.0), grid=(_grid(-4.0, -1.0), _grid(0.5, 2.0))),
}
PROBLEMS = {**EXISTING, **LPF, **PFF, **SWM, **L63S}

# 手法: kind と引数。prs_* はアブレーション
METHODS = {
    "prs":          dict(kind="prs"),
    "prs_noSH":     dict(kind="prs", sh=False),
    "prs_noCont":   dict(kind="prs", continuation=False),      # 内側がリスタート型 SHA（CRN あり）
    "prs_noCRN":    dict(kind="prs", crn=False),
    "prs_noRefine": dict(kind="prs", refine=False),
    "sha_restart":  dict(kind="sha_restart", M=32),            # 素の SHA（リスタート・独立乱数・絞り込みなし）
    "random":       dict(kind="random"),
    "bohb":         dict(kind="bohb", eta=3),
    "prs_bias":     dict(kind="prs_bias"),                      # v2: 粒子数による偏りの補正つき（search/bias.py）。論文には載せない
    "prs_edge":     dict(kind="prs", edge=EDGE_FRAC),           # v2: 勝者が箱の端なら縮めずに広げる
    # v2 の主手法 prs_edge のアブレーション（noRefine は箱を動かさないので edge が効かず prs_noRefine と同じ）
    "prs_edge_noSH":   dict(kind="prs", edge=EDGE_FRAC, sh=False),
    "prs_edge_noCont": dict(kind="prs", edge=EDGE_FRAC, continuation=False),
    "prs_edge_noCRN":  dict(kind="prs", edge=EDGE_FRAC, crn=False),
    # LPF での偏りの対策
    "prs_edge_M4":    dict(kind="prs", edge=EDGE_FRAC, M=4),
    "prs_edge_rc":    dict(kind="prs", edge=EDGE_FRAC, recount=True),
    "prs_edge_M4_rc": dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True),
    # 仕上げ段階つき: prs_edge_M4_rc に、incumbent が 2 ラウンド続けて更新されなければ N/n_div 粒子・全時刻の評価をためて GP で選ぶ段階を加える
    "prs_pol":  dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True, polish=dict(patience=2, n_div=1, width=0.3)),
    "prs_pol2": dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True, polish=dict(patience=2, n_div=2, width=0.3)),
    # 主手法 prs_pol のアブレーション。仕上げなし = prs_edge_M4_rc（既存の結果）
    "prs_pol_noSH":      dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True, sh=False, polish=dict(patience=2, n_div=1, width=0.3)),
    "prs_pol_noCont":    dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True, continuation=False, polish=dict(patience=2, n_div=1, width=0.3)),
    "prs_pol_noCRN":     dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True, crn=False, polish=dict(patience=2, n_div=1, width=0.3)),
    "prs_pol_noRefine":  dict(kind="prs", edge=EDGE_FRAC, M=4, recount=True, refine=False, polish=dict(patience=2, n_div=1, width=0.3)),
    "prs_pol_noRecount": dict(kind="prs", edge=EDGE_FRAC, M=4, polish=dict(patience=2, n_div=1, width=0.3)),
    "prs_pol_noM4":      dict(kind="prs", edge=EDGE_FRAC, recount=True, polish=dict(patience=2, n_div=1, width=0.3)),
}
# 主手法 prs_pm: prs_pol に、直前のラウンドの勝者が箱の端なら候補を問題の既定の M（16 または 9）にする規則を加える
_POL = dict(patience=2, n_div=1, width=0.3)
_PM = dict(kind="prs", edge=EDGE_FRAC, M=4, move=True, recount=True, polish=_POL)
def _drop(**kw):
    d = dict(_PM); d.update(kw)
    return {k: v for k, v in d.items() if v is not None}
METHODS.update({
    "prs_pm":           _drop(),
    "prs_pm_noSH":      _drop(sh=False),
    "prs_pm_noCont":    _drop(continuation=False),
    "prs_pm_noCRN":     _drop(crn=False),
    "prs_pm_noRefine":  _drop(refine=False),
    "prs_pm_noRecount": _drop(recount=None),
    "prs_pm_noM4":      _drop(M=None, move=None),             # 常に既定の M
    "prs_pm_noPolish":  _drop(polish=None),
})
# noRefine（箱は全域のまま, 端にならない）と noM4（常に既定の M）は prs_pol_noRefine・prs_pol_noM4 と同じ計算なので ablation_pol_v2 の結果を使う
PM_ABLATIONS = ["prs_pm_noSH", "prs_pm_noCont", "prs_pm_noCRN", "prs_pm_noRecount", "prs_pm_noPolish"]
# 主手法 prs_inc: prs_pm に、2 ラウンド目から incumbent を候補に入れて改善をラウンド内で判定する規則を加える
_INC = dict(_PM, keep_inc=True)
def _dropi(**kw):
    d = dict(_INC); d.update(kw)
    return {k: v for k, v in d.items() if v is not None}
METHODS.update({
    "prs_inc":           _dropi(),
    "prs_inc_noSH":      _dropi(sh=False),
    "prs_inc_noCont":    _dropi(continuation=False),
    "prs_inc_noCRN":     _dropi(crn=False),
    "prs_inc_noRefine":  _dropi(refine=False),
    "prs_inc_noRecount": _dropi(recount=None),
    "prs_inc_noM4":      _dropi(M=None, move=None),
    "prs_inc_noPolish":  _dropi(polish=None),
})
# 「incumbent を入れない」= prs_pm（pmf_v2 の結果）
# 改善しないラウンドの箱の更新: 最初の区間の上位の重心が箱の端なら広げ、それ以外は弱く縮める
_STALL = dict(gamma=0.8, top=0.25, frac=EDGE_FRAC)
METHODS.update({
    "prs_st":      dict(kind="prs", stall_rule=_STALL),
    "prs_edge_st": dict(kind="prs", edge=EDGE_FRAC, stall_rule=_STALL),
    # 数え直しと組み合わせる
    "prs_rc":         dict(kind="prs", recount=True),
    "prs_rc_st":      dict(kind="prs", recount=True, stall_rule=_STALL),
    "prs_edge_rc_st": dict(kind="prs", edge=EDGE_FRAC, recount=True, stall_rule=_STALL),
})
# 仕上げ段階の見直し（PFF の計算時間の予算で仕上げが割高）: 切り替えを遅らせる（patience=3）、仕上げを N/2 粒子・2 点に（n_div=2）
METHODS.update({
    "prs_pm_p3":   dict(_PM, polish=dict(_POL, patience=3)),
    "prs_pm_nd2":  dict(_PM, polish=dict(_POL, n_div=2)),
    "prs_inc_p3":  dict(_INC, polish=dict(_POL, patience=3)),
    "prs_inc_nd2": dict(_INC, polish=dict(_POL, n_div=2)),
})
INC_ABLATIONS = ["prs_inc_noSH", "prs_inc_noCont", "prs_inc_noCRN", "prs_inc_noRefine", "prs_inc_noRecount", "prs_inc_noM4", "prs_inc_noPolish"]
POL_ABLATIONS = ["prs_pol_noSH", "prs_pol_noCont", "prs_pol_noCRN", "prs_pol_noRefine", "prs_pol_noRecount", "prs_pol_noM4"]
FIX_METHODS = ["prs_edge_M4", "prs_edge_rc", "prs_edge_M4_rc"]
POLISH_METHODS = ["prs_pol", "prs_pol2"]
METHODS_V1 = ["prs", "prs_noSH", "prs_noCont", "prs_noCRN", "prs_noRefine", "sha_restart", "random", "bohb"]          # grid "existing"（v1 の 240 ラン）の手法

# =====================================================================
# 統一実行（RTX 3090, GPU のみ, 2026-12-09, 主手法 prs_inc・この 3090 で統一・指標は粒子ステップ）
# =====================================================================
# 2 次元でグリッドを持つ問題（グリッドの最良点を基準にする）。l63・l96_lpf は旧版との対応のため（安い）。
U_GRID_PROBLEMS = ["rw", "l63", "l63s", "l96", "l96_lpf", "l96abs_lpf", "l96exp_pff"]
# 3 次元以上（グリッドなし）。A7（5 次元以上）は *5
U_HIGHD_PROBLEMS = ["modrsw_lpf3", "l96abs_lpf5", "l96exp_pff5", "modrsw_lpf5"]
U_PROBLEMS = U_GRID_PROBLEMS + U_HIGHD_PROBLEMS
U_METHODS = ["prs_inc", "sha_restart", "random", "bohb"]
U_SEEDS = list(range(10))
U_SHA_K = (1, 2, 5)                       # sha_restart は途中で止められないので予算 k·N·T を別に（k=10 は u_main）
U_ABL_PROBLEMS = ["rw", "l63s", "l96", "l96abs_lpf"]   # アブレーション（INC_ABLATIONS）

# =====================================================================
# 簡素化した主手法とやり直し
# =====================================================================
# prs_main = prs_inc から M=4 と M_move を外したもの（= prs_inc_noM4 と同じ計算）:
#   SH・継続・領域の更新（端の規則つき）・増分判定（数え直し）・精密探索（仕上げ）・incumbent の持ち越し。CRN は入れたまま。
_MAIN = dict(kind="prs", edge=EDGE_FRAC, recount=True, polish=_POL, keep_inc=True)
def _dropm(**kw):
    d = dict(_MAIN); d.update(kw)
    return {k: v for k, v in d.items() if v is not None}
METHODS.update({
    "prs_main":           _dropm(),
    "prs_main_noSH":      _dropm(sh=False),
    "prs_main_noCont":    _dropm(continuation=False),
    "prs_main_noRefine":  _dropm(refine=False),
    "prs_main_noRecount": _dropm(recount=None),
    "prs_main_noPolish":  _dropm(polish=None),
    "prs_main_noInc":     _dropm(keep_inc=None),
    "prs_main_noCRN":     _dropm(crn=False),
    # GP + EI のベイズ最適化: A = N 粒子（K 評価）、B = N/4 粒子（評価回数 4 倍）
    "bo_ei":  dict(kind="bo", n_div=1),
    "bo_ei4": dict(kind="bo", n_div=4),
})
MAIN_ABLATIONS = ["prs_main_noSH", "prs_main_noCont", "prs_main_noRefine", "prs_main_noRecount", "prs_main_noPolish",
                  "prs_main_noInc", "prs_main_noCRN"]
# L96 の旧設定（bootstrap）は外す
W_GRID_PROBLEMS = ["rw", "l63", "l63s", "l96abs_lpf", "l96exp_pff"]     # l96_lpf（線形観測）は本文から外す（。結果は w_main_gpu に残る）
W_HIGHD_PROBLEMS = list(U_HIGHD_PROBLEMS)
W_ABL_PROBLEMS = ["rw", "l63s", "l96abs_lpf"]            # l96_lpf の結果は w_ablation_gpu に残る
W_ABL_SWM_PROBLEMS = ["modrsw_lpf3"]                      # 浅水方程式でのアブレーション
# 遠い初期値: rw は従来と同じ。l96abs_lpf のグリッド最良は正規化座標で (0.33, 0.33) なので、遠い角 2 つ
W_FAR_STARTS = {"rw": [(0.9, 0.9), (0.9, 0.1)], "l96abs_lpf": [(0.9, 0.9), (0.9, 0.1)]}
W_BO = ["bo_ei", "bo_ei4"]

# =====================================================================
# 主手法から incumbent の持ち越しを外す
# =====================================================================
# prs_fin = prs_main_noInc と同じ計算: SH・継続・領域の更新（端の規則つき）・増分判定（数え直し）・精密探索（仕上げ）。CRN は入れたまま。
# 既にある prs_main_noInc の結果（rw・l63s・l96abs_lpf・l96_lpf: w_ablation、modrsw_lpf3: w_ablation_swm）はそのまま使い、残りを同じ手法名で流す。
FIN = "prs_main_noInc"
def _dropf(**kw):
    d = dict(_MAIN); d.update(keep_inc=None); d.update(kw)
    return {k: v for k, v in d.items() if v is not None}
METHODS.update({
    "prs_fin_noSH":      _dropf(sh=False),
    "prs_fin_noCont":    _dropf(continuation=False),
    "prs_fin_noRefine":  _dropf(refine=False),
    "prs_fin_noRecount": _dropf(recount=None),
    "prs_fin_noPolish":  _dropf(polish=None),
    "prs_fin_noCRN":     _dropf(crn=False),
    # 候補数を予算に比例させた SHA（予算 k·N·T で 32k 点。段の構成と粒子数は sha_restart の k = 1 と同じ）
    "sha_wide":          dict(kind="sha_restart", M=32, wide=True),
})
FIN_ABLATIONS = ["prs_fin_noSH", "prs_fin_noCont", "prs_fin_noRefine", "prs_fin_noRecount", "prs_fin_noPolish", "prs_fin_noCRN"]
X_MAIN_PROBLEMS = ["l63", "l96exp_pff", "l96abs_lpf5", "l96exp_pff5", "modrsw_lpf5"]     # prs_main_noInc がまだない問題
X_SHA_K = (2, 5, 10)                                                                      # k = 1 は sha_restart（u_sha_k）と同じ
X_SHA_PROBLEMS = ["rw", "l63", "l63s", "l96abs_lpf", "l96exp_pff", "l96abs_lpf5", "l96exp_pff5"]
X_SHA_SWM_PROBLEMS = ["modrsw_lpf3", "modrsw_lpf5"]

# γ（改善したときに箱を縮める率）・ψ（端・停滞のときに箱を広げる率）の感度。既定は (0.5, 1.2)。
Y_GAMMA, Y_PSI = (0.3, 0.5, 0.7), (1.0, 1.2, 1.5)
Y_GP = [(g, p) for g in Y_GAMMA for p in Y_PSI if (g, p) != (GAMMA, PSI)]          # 3×3 の残り 8 組（rw・l63s・l96abs_lpf）
Y_GP_SWM = [(0.3, PSI), (0.7, PSI), (GAMMA, 1.0), (GAMMA, 1.5)]                      # modrsw_lpf3 は 1 つずつ変える 4 組（1 本 約 12 分）

# =====================================================================
# EnKF のパラメータを PRS で探索する（付録用, 2026-12-25）
# =====================================================================
# L96 の |x| 全成分の観測（l96abs_lpf と同じデータ）。探索 = σ_sys・σ_obs・乗法インフレーション・Gaspari–Cohn の局所化の半幅。
# enkf_l96 の格子: n = 1000 のスコア最良は (0.38, 0.5, 1.0, 4)（σ_obs が格子の下端だったので下を 0.2 まで広げる）、格子の 7〜9 割が発散。
PROBLEMS["l96abs_enkf4"] = dict(model="l96abs", model_kw=dict(obs_stride=1), filter="enkf",
                                names=("sys", "obs", "infl", "loc"), N=1000, M=9,
                                lo=(0.1, 0.2, 1.0, 2.0), hi=(1.5, 4.0, 1.2, 16.0))
Z_PROBLEMS = ["l96abs_enkf4"]
# 線形観測の L96（EnKF が適する設定）でやり直す。sys・obs の範囲は l96 / l96_lpf と同じ
PROBLEMS["l96_enkf4"] = dict(model="l96", filter="enkf", names=("sys", "obs", "infl", "loc"), N=1000, M=9,
                             lo=(0.1, 1.0, 1.0, 2.0), hi=(1.0, 3.5, 1.2, 16.0))
Z_LIN_PROBLEMS = ["l96_enkf4"]
Z_METHODS = [FIN, "prs_fin_noCont", "prs_fin_noSH", "sha_restart", "bohb", "random", "bo_ei", "bo_ei4"]
