# -*- coding: utf-8 -*-
"""
実行エンジン（探索手法から共通に使う）
====================================
- Problem: モデル・フィルタ・データ・探索空間・目標粒子数 N をまとめたもの。
- evaluate: 候補をそれぞれ n 粒子で全時刻走らせる（grid・random search・最終評価）。
- successive_halving: 候補を n0 粒子で始め、区間の境で上位を残して粒子を複製して続ける（PRS の内側）。
  継続なし（リスタート型 SHA）は search/baselines.py が evaluate を段ごとに呼んで作る。

時刻を外側に回す（time-outer）: 各時刻で生き残っている全候補を 1 回のカーネル呼び出しでまとめて進める。
乱数は rng.py のキー方式。crn=True なら全候補が同じキー（共通乱数）、False なら候補番号をキーに入れる。
コストは粒子ステップ数 Σ(候補数 × 粒子数 × 観測ステップ数) で数える（旧 src/search/zoom.py と同じ）。
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

from . import rng as R


@dataclass
class Space:
    names: tuple
    lo: np.ndarray
    hi: np.ndarray

    @property
    def dim(self):
        return len(self.names)

    def clip(self, x):
        return np.minimum(np.maximum(x, self.lo), self.hi)


class Problem:
    def __init__(self, model, filt, space, N, seed=0, obs=None, truth=None, T=None, t_score=0):
        """t_score: スコア（対数尤度など）を数え始める時刻。それより前は立ち上がり（フィルタは走らせるがスコアに入れない）。"""
        self.model, self.filter, self.space, self.N, self.seed = model, filt, space, int(N), int(seed)
        self.t_score = int(t_score)
        if obs is None:
            obs, truth = model.load_data()
        if T is not None:
            obs = obs[:T]
            truth = None if truth is None else truth[:T]
        self.obs, self.truth = obs, truth
        self.T = len(obs)
        self.mean0 = model.init_mean(obs)
        if model.meta.get("init_truth") and truth is not None:
            self.mean0 = np.asarray(truth[0], float).copy()     # 双子実験で真値の周りから始める（|x| 観測の符号を決めるため, Hu & van Leeuwen 2021 §3）

    def params(self, phi):
        """探索空間の点 phi (B, d) → カーネルに渡す P (B, k)。並びは filter.param_names。
        探索しないパラメータ（LPF の jit・alpha など）は filter.defaults の値で埋める。"""
        phi = np.atleast_2d(np.asarray(phi, dtype=np.float64))
        names = tuple(getattr(self.filter, "param_names", self.space.names))
        if names == tuple(self.space.names):
            return np.ascontiguousarray(phi)
        # 探索空間の "log_<名前>" はフィルタの <名前> = 10^値（l63s の log_sys）。
        # 既にフィルタが log_ の名前で持つもの（LPF/PFF の log_alpha など）はそのまま渡す。
        sn = list(self.space.names)
        missing = [nm for nm in sn if nm not in names and not (nm.startswith("log_") and nm[4:] in names)]
        assert not missing, f"探索空間の名前 {missing} がフィルタのパラメータ {names} にない"
        P = np.empty((len(phi), len(names)))
        for k, nm in enumerate(names):
            if nm in sn:
                P[:, k] = phi[:, sn.index(nm)]
            elif "log_" + nm in sn:
                P[:, k] = 10.0 ** phi[:, sn.index("log_" + nm)]
            else:
                P[:, k] = self.filter.defaults[nm]
        return P


# =====================================================================
# コスト（予算の単位）
# =====================================================================
def step_cost(prob, n):
    """1 候補・1 時刻・n 粒子のコスト。既定は粒子ステップ数 n。フィルタが計算時間のモデル step_cost(n) を持てばそれ
    （PFF: CPU 1 スレッドの計算時間 µs, 粒子数の 2 乗の項を含む）。"""
    f = getattr(prob.filter, "step_cost", None)
    return int(n) if f is None else int(f(int(n)))


def run_cost(prob, B, n, steps):
    return int(B) * step_cost(prob, n) * int(steps)


def n_for_budget(prob, per_cand_step):
    """1 候補 1 時刻あたり per_cand_step のコストで使える最大の粒子数（1 以上）。線形コストなら floor(per_cand_step)。"""
    if getattr(prob.filter, "step_cost", None) is None:
        return max(1, int(per_cand_step))
    n = 1
    while step_cost(prob, n + 1) <= per_cand_step:
        n += 1
    return n


def sh_cost(prob, M, eta=0.5, prune=True, n0=None):
    """successive_halving(prob, M 候補) のコスト（予定だけを計算, 走らせない）。"""
    N, T = prob.N, prob.T
    n_ck = int(np.ceil(np.log(M) / np.log(1.0 / eta))) if M > 1 else 0
    segs = segment_bounds(T, n_ck, prob.t_score) if prune else [(0, T)]
    n = max(1, N // M) if n0 is None else int(n0)
    B, c = M, 0
    for si, (t0, t1) in enumerate(segs):
        c += run_cost(prob, B, n, t1 - t0)
        if prune and si < len(segs) - 1 and B > 1:
            keep = max(1, int(np.ceil(eta * B)))
            n = max(n, N // keep)
            B = keep
    return int(c)


# =====================================================================
# 乱数のキー
# =====================================================================
def keys(seed, rnd, purpose, cand_ids, crn):
    """候補ごとの基点 (B,) uint64。crn=True なら全候補で同じ（cand=-1）。"""
    if crn:
        k = R.key_base(seed, rnd, purpose, -1)
        return np.full(len(cand_ids), k, dtype=np.uint64)
    return np.array([R.key_base(seed, rnd, purpose, int(c)) for c in cand_ids], dtype=np.uint64)


@njit
def _init_cloud(X, kb, mean0, std):
    """X (B, n, D) を初期アンサンブルで埋める。候補 b の粒子 i は基点 kb[b] の粒子 i の乱数（CRN なら全候補で同一）。"""
    B, n, D = X.shape
    z = np.empty(D)
    for b in range(B):
        tb = R.time_base(kb[b], -1)
        for i in range(n):
            R.fill_normals(R.part_base(tb, i), z)
            for d in range(D):
                X[b, i, d] = mean0[d] + std[d] * z[d]


def init_cloud(prob, B, n, kb_init):
    X = np.empty((B, n, prob.model.dim))
    _init_cloud(X, kb_init, prob.mean0, np.broadcast_to(np.asarray(prob.model.init_std, float), (prob.model.dim,)).copy())
    return X


# =====================================================================
# 全時刻の評価（grid・random search・最終評価・リスタート型 SHA の各段）
# =====================================================================
def evaluate(prob, phi, n, rnd, cand_ids, crn, t1=None, batch=None, checkpoints=None):
    """phi (B, d) の各候補を n 粒子で時刻 0..t1-1 まで走らせる。返り値 dict(score (B,), rmse (B,), cost)。
    rnd・cand_ids は乱数のキー（独立乱数なら候補番号ごとに別の乱数）。batch で同時に走らせる候補数を制限（メモリ）。
    checkpoints（時刻の列）を渡すと、各時刻 t までの累積スコア（t 未満の和）も cum (len, B) として返す。"""
    if getattr(prob.filter, "gpu", False):
        from . import gpu
        return gpu.evaluate(prob, phi, n, rnd, cand_ids, crn, t1=t1, batch=batch, checkpoints=checkpoints)
    phi = np.atleast_2d(np.asarray(phi, dtype=np.float64))
    B = len(phi)
    t1 = prob.T if t1 is None else int(t1)
    cand_ids = np.asarray(cand_ids)
    batch = B if batch is None else int(batch)
    score = np.zeros(B)
    se = np.zeros(B)
    ncnt = 0
    ck = [] if checkpoints is None else [int(c) for c in checkpoints]
    cum = np.zeros((len(ck), B))
    for s in range(0, B, batch):
        sl = slice(s, min(B, s + batch))
        P = prob.params(phi[sl])
        ids = cand_ids[sl]
        kbi = keys(prob.seed, rnd, R.P_INIT, ids, crn)
        kbf = keys(prob.seed, rnd, R.P_FORECAST, ids, crn)
        kbr = keys(prob.seed, rnd, R.P_RESAMPLE, ids, crn)
        X = init_cloud(prob, len(ids), n, kbi)
        sc = np.zeros(len(ids))
        sq = np.zeros(len(ids))
        cnt = 0
        for t in range(t1):
            for j, c in enumerate(ck):
                if c == t:
                    cum[j, sl] = sc
            inc, est = prob.filter.step(X, P, prob.obs[t], t, kbf, kbr)
            if t >= prob.t_score:
                sc += inc
            if prob.truth is not None and t >= prob.model.burn_in:
                sq += np.mean((est - prob.truth[t]) ** 2, axis=1)
                cnt += 1
        score[sl] = sc
        for j, c in enumerate(ck):
            if c >= t1:
                cum[j, sl] = sc
        se[sl] = sq
        ncnt = cnt
    rmse = np.sqrt(se / ncnt) if ncnt > 0 else np.full(B, np.nan)
    out = dict(score=score, rmse=rmse, cost=run_cost(prob, B, n, t1))
    if checkpoints is not None:
        out["cum"] = cum
    return out


# =====================================================================
# successive halving（継続あり）= PRS の内側
# =====================================================================
def segment_bounds(T, n_ck, t_score=0):
    """スコアを数える区間 [t_score, T) を n_ck+1 等分する。最初の区間は時刻 0 から（立ち上がりを含む）。
    t_score=0 なら旧 src/crn.segment_bounds と同じ（T を n_ck+1 等分）。"""
    L = T - t_score
    ck = sorted(set(t_score + int(round(L * k / (n_ck + 1))) for k in range(1, n_ck + 1)))
    b = [0] + [c for c in ck if 0 < c < T] + [T]
    return list(zip(b[:-1], b[1:]))


def successive_halving(prob, phi, rnd, eta=0.5, n_ck=None, crn=True, prune=True, n0=None, recount=False, tail_t0=None):
    """phi (M, d) を n0 = N // M 粒子で始め、各区間の終わりで上位 ceil(eta·B) を残し、
    粒子数を N // keep に増やして（タイル複製）続ける。prune=False なら全候補を n0 のまま最後まで（アブレーション）。
    返り値 dict(winner, score (M,), elim_t (M,), cost, schedule, seg_inc)。score は各候補が落とされた時点までの累積スコア。
    seg_inc (区間数, M) は各区間のスコア増分（その区間に残っていない候補は NaN）。偏りのモデル（search/bias.py）が使う。
    recount=True: 最後の判定（1 つに絞る判定）を、その区間（残った候補がみな同じ粒子数）のスコアの増分だけで行う。
    tail_t0: 時刻 tail_t0 以降（t_score 以降）のスコアを tail (M,) に別に数える。M の違うラウンドどうしを同じ区間で比べるため。"""
    if getattr(prob.filter, "gpu", False):
        from . import gpu
        return gpu.successive_halving(prob, phi, rnd, eta=eta, n_ck=n_ck, crn=crn, prune=prune, n0=n0,
                                      recount=recount, tail_t0=tail_t0)
    phi = np.atleast_2d(np.asarray(phi, dtype=np.float64))
    M = len(phi)
    N, T = prob.N, prob.T
    if n_ck is None:
        n_ck = int(np.ceil(np.log(M) / np.log(1.0 / eta))) if M > 1 else 0
    segs = segment_bounds(T, n_ck, prob.t_score) if prune else [(0, T)]
    n = max(1, N // M) if n0 is None else int(n0)
    active = np.arange(M)
    P_all = prob.params(phi)
    kbi = keys(prob.seed, rnd, R.P_INIT, active, crn)
    kbf_all = keys(prob.seed, rnd, R.P_FORECAST, active, crn)
    kbr_all = keys(prob.seed, rnd, R.P_RESAMPLE, active, crn)
    X = init_cloud(prob, M, n, kbi)
    score = np.zeros(M)
    elim_t = np.full(M, T)
    cost = 0
    sched = []
    seg_inc = np.full((len(segs), M), np.nan)
    tail = np.zeros(M)
    t_tail = None if tail_t0 is None else max(int(tail_t0), prob.t_score)
    for si, (t0, t1) in enumerate(segs):
        P = P_all[active]
        kbf, kbr = kbf_all[active], kbr_all[active]
        s0 = score[active].copy()
        for t in range(t0, t1):
            inc, _ = prob.filter.step(X, P, prob.obs[t], t, kbf, kbr)
            if t >= prob.t_score:
                score[active] += inc
            if t_tail is not None and t >= t_tail:
                tail[active] += inc
        seg_inc[si, active] = score[active] - s0
        cost += run_cost(prob, len(active), n, t1 - t0)
        sched.append((t0, t1, len(active), n))
        if prune and si < len(segs) - 1 and len(active) > 1:
            B = len(active)
            keep = max(1, int(np.ceil(eta * B)))
            rank = score[active] - s0 if (recount and keep == 1) else score[active]
            order = np.argsort(-rank, kind="stable")[:keep]
            dropped = np.setdiff1d(np.arange(B), order)
            elim_t[active[dropped]] = t1
            n_new = max(n, N // keep)
            tile = np.arange(n_new) % n
            X = np.ascontiguousarray(X[order][:, tile, :])
            active = active[order]
            n = n_new
    win = active[int(np.argmax(score[active]))]
    return dict(winner=int(win), score=score, elim_t=elim_t, cost=int(cost), schedule=sched,
                survivors=active.copy(), seg_inc=seg_inc, tail=tail)
