# -*- coding: utf-8 -*-
"""
探索手法: PRS（とそのアブレーション）、リスタート型 SHA、random search
=====================================================================
どの手法も 1 回の探索の予算を粒子ステップ数で数える（PRS は 1 ラウンド N·T, K ラウンドで K·N·T）。

PRS（旧 src/search/zoom.py の zoom_search を d 次元に一般化）:
  各ラウンドで探索箱（中心 c, 幅 w を大域境界 B で切ったもの）から M 候補を LHS で選び、
  successive halving（継続あり）で 1 つに絞る。ラウンドの勝者がそれまでの最良（incumbent）を超えれば
  incumbent を更新して w ← γw、超えなければ w ← ψw。中心は incumbent に置く。
アブレーションのスイッチ:
  sh=False          候補を N/M 粒子のまま最後まで走らせて最良を選ぶ（再配分なし）
  continuation=False 内側をリスタート型 SHA にする（段ごとに時刻 0 から再実行）
  crn=False         候補ごとに独立な乱数
  refine=False      箱を動かさない（毎ラウンド初期の箱から選ぶ）
v2 の追加:
  edge=frac         勝者が箱の端なら縮めずに広げる
  keep_inc=True     2 ラウンド目から incumbent を候補の 1 つ（先頭）に入れ、新しい候補は M−1 個。勝者が incumbent 以外なら改善とする
                    （改善の判定がラウンド内の CRN つき比較になる。ラウンド間で雑音のある値を比べない）
  M_move=m          直前のラウンドの勝者が箱の端にあった（箱が動いている）ラウンドだけ候補を m 個にする。
                    M=4 だと坂の途中でも勝者が内側に来て箱が縮み、遠い初期値から届かないため
  recount=True      最後の判定を同じ粒子数の区間のスコアだけで行い、ラウンド間の比較には勝者の最後の区間
                    （N 粒子, 毎ラウンド同じ時間区間）のスコアを使う（少ない粒子での偏りを除く）
  polish=dict(...)  仕上げ段階: incumbent が patience ラウンド続けて更新されなかったら、
                    残りのラウンドは SH をやめ、N/n_div 粒子・全時刻の CRN 評価を 1 ラウンドに n_div 点ずつためる。
                    incumbent はたまった評価に当てはめた GP の事後平均の最大点（3 点未満なら評価の最大）。
                    点の置き方: 仕上げの最初の点は incumbent。仕上げの前半は incumbent を中心に幅 width（全域の割合）の箱に LHS、
                    後半は現在の推定点を中心に幅 width/2 の箱に LHS。
  stall_rule=dict(gamma=g, top=q, frac=f)  改善しないラウンドの箱の更新。SH の最初の区間（全候補が N/M 粒子・CRN）の
                    上位 ceil(qM) 個（2 個以上）の重心が箱の端（幅の f 以内, 全域の境界でない側）にあれば、小粒子数でも
                    箱の外に良い方向がある（まだ最適点を探せていない）とみなして ψ で広げる。それ以外は最適点が箱の中にあるとみなして g で弱く縮める。
                    （1 位の点の位置だけで判定すると、端の領域が 2 次元で箱の 75% を占め、ほとんど広げる側になる）
                    stall_rule=None（既定）は従来どおり、改善しなければ ψ で広げる。
"""
import time

import numpy as np

from ..engine import evaluate, n_for_budget, run_cost, segment_bounds, sh_cost, successive_halving
from .surrogate import gp_argmax

WIDTH_FLOOR = 1e-6
POLISH_RND = 5000            # 仕上げ段階の評価の乱数（全点で共通 = CRN。SH は 0..K-1、最終評価は 9000）


def box(center, width, space):
    lo = np.maximum(space.lo, center - width / 2)
    hi = np.minimum(space.hi, center + width / 2)
    return lo, hi


def at_box_edge(x, lo, hi, space, frac):
    """x が箱 [lo, hi] の端にあるか: いずれかの軸で、全域の境界でない側の端から幅の frac 以内。"""
    w = hi - lo
    tol = 1e-9 * (space.hi - space.lo)           # 全域の箱の端が丸め誤差で境界の内側に出る場合を除く
    near_lo = (x - lo < frac * w) & (lo > space.lo + tol)
    near_hi = (hi - x < frac * w) & (hi < space.hi - tol)
    return bool(np.any(near_lo | near_hi))


def sample_box(lo, hi, M, rng, method="lhs"):
    d = len(lo)
    if method == "lhs":
        u = (np.arange(M)[:, None] + rng.random((M, d))) / M
        for j in range(d):
            rng.shuffle(u[:, j])
    elif method == "random":
        u = rng.random((M, d))
    else:
        raise ValueError(method)
    return lo + u * (hi - lo)


# =====================================================================
# リスタート型 SHA（1 ラウンド分）
# =====================================================================
def restart_sha(prob, phi, rnd, eta=0.5, crn=False, budget=None, wide=1):
    """phi (M, d) を段ごとに時刻 0 から走らせ直す SHA。段 r の候補数 B_r（M, ceil(ηM), ..., 2）、
    各段に予算 budget / (段数) を等分し、粒子数 n_r = budget / (段数 · B_r · T)。既定の budget = N·T（PRS の 1 ラウンドと同じ）。
    返り値 dict(winner, score（最後に評価された段のスコア）, n_last（その段の粒子数）, cost, rungs)。"""
    phi = np.atleast_2d(phi)
    M, T = len(phi), prob.T
    budget = run_cost(prob, 1, prob.N, T) if budget is None else budget
    # wide = k > 1（sha_wide）: 候補数を k 倍（phi は M·k 点）、段の構成と各段の粒子数は「M 点・予算 budget/k」のときと同じ。
    # 各段で残す数も k 倍（最後の段は 2k 点）。コストは k 倍 = budget。
    wide = int(wide)
    assert M % wide == 0
    M, budget = M // wide, budget / wide
    sizes = [M]
    while sizes[-1] > 1:
        sizes.append(max(1, int(np.ceil(eta * sizes[-1]))))
    sizes = sizes[:-1] if len(sizes) > 1 else sizes          # 1 候補だけの段は作らない
    n_r = len(sizes)
    active = np.arange(M * wide)
    score = np.full(M * wide, -np.inf)
    n_last = np.zeros(M * wide, dtype=np.int64)
    cost = 0
    rungs = []
    for r, B in enumerate(sizes):
        n = n_for_budget(prob, budget / (n_r * B * T))      # 線形コストなら floor(budget / (段数·B·T))
        ev = evaluate(prob, phi[active], n, rnd * 100 + r, active, crn)
        score[active] = ev["score"]
        n_last[active] = n
        cost += ev["cost"]
        rungs.append((len(active), n))
        if r < n_r - 1:
            keep = sizes[r + 1] * wide
            active = active[np.argsort(-ev["score"], kind="stable")[:keep]]
    win = active[int(np.argmax(score[active]))]
    return dict(winner=int(win), score=score, n_last=n_last, cost=int(cost), rungs=rungs)


# =====================================================================
# PRS（外側の箱の絞り込み）
# =====================================================================
def prs(prob, center0, width0, M=16, K=10, eta=0.5, gamma=0.5, psi=1.2, sampling="lhs",
        sh=True, continuation=True, crn=True, refine=True, edge=None, keep_inc=False, M_move=None, recount=False, polish=None, stall_rule=None, search_seed=None, verbose=False,
        budget=None):
    """budget を与えると、ラウンド数を K で決めず、次のラウンドのコスト（予定から計算）が残りの予算に収まる限り続ける。
    計算時間が粒子数に比例しないフィルタ（PFF）で、ほかの手法と同じ計算時間の予算にするため。"""
    sp = prob.space
    center = np.asarray(center0, dtype=float).copy()
    width = np.asarray(width0, dtype=float).copy()
    ss = prob.seed if search_seed is None else search_seed
    inc_phi, inc_score = None, -np.inf
    hist, cost = [], 0
    t_start = time.perf_counter()
    stall, pol, moving = 0, None, False
    # M_move があるとき、ラウンド間の比較（recount）は M_move の SH の最後の区間で行う。この区間は M の SH の最後の区間にも含まれ、
    # どちらでも N 粒子で走る（区間の長さが M で違うと、短い区間のスコアが高く出て比べられない）
    tail_t0 = None
    if M_move is not None and recount and continuation and sh and not keep_inc:
        n_ck = lambda m: int(np.ceil(np.log(m) / np.log(1.0 / eta))) if m > 1 else 0
        if n_ck(M_move) != n_ck(M):
            tail_t0 = segment_bounds(prob.T, max(n_ck(M), n_ck(M_move)), prob.t_score)[-1][0]
    def _round_cost(m):
        if continuation:
            return sh_cost(prob, m, eta, prune=sh)
        return run_cost(prob, 1, prob.N, prob.T)
    def _polish_cost():
        nd = int(polish.get("n_div", 1))
        return run_cost(prob, nd, max(1, prob.N // nd), prob.T)
    k = 0
    while True:
        if budget is None and k >= K:
            break
        if polish is not None and pol is None and stall >= polish.get("patience", 2):
            left = K - k if budget is None else int((budget - cost) // _polish_cost())
            if left <= 0:
                break
            pol = _polish_start(prob, inc_phi, left, polish, ss)
        if budget is not None:
            nxt = _polish_cost() if pol is not None else _round_cost(
                (M_move if (moving and M_move is not None) else M))
            if cost + nxt > budget:
                break
        if pol is not None:
            r = _polish_round(prob, pol, k)
            inc_phi = r["inc_phi"]
            cost += r["cost"]
            hist.append(dict(round=k, lo=pol["lo"], hi=pol["hi"], phi=r["phi"], score=r["score"], winner=0,
                             win_phi=inc_phi.copy(), win_score=r["inc_score"], improved=False,
                             inc_phi=inc_phi.copy(), inc_score=r["inc_score"], cost=r["cost"],
                             wall=time.perf_counter() - t_start, elim_t=None, n_last=None, at_edge=False,
                             polish=True))
            k += 1
            continue
        rng = np.random.default_rng([ss, 1000 + k])
        lo, hi = box(center, width, sp) if refine else box(np.asarray(center0, float), np.asarray(width0, float), sp)
        m_k = M_move if (moving and M_move is not None) else M
        use_inc = keep_inc and inc_phi is not None
        phi = sample_box(lo, hi, m_k - 1 if use_inc else m_k, rng, sampling)
        if use_inc:
            phi = np.vstack([inc_phi[None, :], phi])
        if continuation:
            r = successive_halving(prob, phi, k, eta=eta, crn=crn, prune=sh, recount=recount, tail_t0=tail_t0)
        else:
            r = restart_sha(prob, phi, k, eta=eta, crn=crn)
        w = r["winner"]
        win_phi, win_score = phi[w], float(r["score"][w])
        if recount and continuation:
            win_score = float(r["seg_inc"][-1][w] if tail_t0 is None else r["tail"][w])
        improved = inc_phi is None or (w != 0 if use_inc else win_score > inc_score)
        if improved or use_inc:                  # keep_inc: incumbent の値もこのラウンドの値にする（記録用, 判定には使わない）
            inc_phi, inc_score = win_phi.copy(), win_score
        stall = 0 if improved else stall + 1
        cost += r["cost"]
        hist.append(dict(round=k, lo=lo, hi=hi, phi=phi, score=r["score"], winner=w,
                         win_phi=win_phi, win_score=win_score, improved=improved,
                         inc_phi=inc_phi.copy(), inc_score=inc_score, cost=r["cost"],
                         wall=time.perf_counter() - t_start,
                         elim_t=r.get("elim_t"), n_last=r.get("n_last")))
        if verbose:
            print(f"[round {k+1}/{K}] box {np.round(lo,4)}-{np.round(hi,4)} winner {np.round(win_phi,4)} "
                  f"score {win_score:.2f} {'+' if improved else '.'} inc {np.round(inc_phi,4)} {inc_score:.2f}")
        at_edge = improved and edge is not None and at_box_edge(win_phi, lo, hi, sp, edge)
        hist[-1]["at_edge"] = bool(at_edge)
        hist[-1]["M"] = int(m_k)
        moving = bool(at_edge)
        # stall: 改善しないとき、最初の区間の 1 位 L の位置で「まだ外を探していない」か「最適点が箱の中」かを分ける
        f_stall = psi
        if stall_rule is not None and not improved:
            s0 = np.asarray(r["seg_inc"][0] if "seg_inc" in r else r["score"], float)
            n_top = max(2, int(np.ceil(stall_rule.get("top", 0.25) * len(phi))))
            top = np.argsort(-np.nan_to_num(s0, nan=-np.inf), kind="stable")[:n_top]
            u = (phi[top].mean(0) - lo) / np.maximum(hi - lo, 1e-300)       # 上位の重心（箱を [0,1] にした座標）
            tol = 1e-9 * (sp.hi - sp.lo)
            fr = stall_rule.get("frac", 0.25)
            out = bool(np.any(((u < fr) & (lo > sp.lo + tol)) | ((u > 1 - fr) & (hi < sp.hi - tol))))
            f_stall = psi if out else stall_rule.get("gamma", 0.8)
            hist[-1]["lead"] = int(top[0])
            hist[-1]["top_u"] = u
            hist[-1]["stall_expand"] = out
        if refine:
            center = sp.clip(inc_phi)
            # edge: 勝者が箱の端（全域の境界でない側）にあれば、改善しても縮めずに ψ で広げる（信頼領域法の考え方）
            width = np.maximum(WIDTH_FLOOR, width * (gamma if improved and not at_edge else (psi if improved else f_stall)))
        k += 1
    return dict(phi=inc_phi, score=inc_score, cost=int(cost), history=hist)


def _lhs01(n, d, rng):
    u = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        rng.shuffle(u[:, j])
    return u


def _polish_start(prob, inc_phi, rounds_left, cfg, ss):
    """仕上げ段階の状態。前半 ceil(残りラウンド/2) ラウンド分の点（最初の点 = incumbent）を先に LHS で決めておく。"""
    sp = prob.space
    nd = int(cfg.get("n_div", 1))
    w = cfg.get("width", 0.3) * (sp.hi - sp.lo)
    lo, hi = box(inc_phi, w, sp)
    n1 = nd * ((rounds_left + 1) // 2)
    n2 = nd * rounds_left - n1
    rng = np.random.default_rng([ss, 3000])
    first = np.vstack([inc_phi[None, :], lo + _lhs01(n1 - 1, sp.dim, rng) * (hi - lo)])
    return dict(nd=nd, n=max(1, prob.N // nd), w=w, lo=lo, hi=hi, n1=n1, n2=n2, pts=first, rng=rng,
                X=np.zeros((0, sp.dim)), y=np.zeros(0), est=inc_phi.copy())


def _polish_round(prob, pol, k):
    sp = prob.space
    i0 = len(pol["y"])
    if i0 == pol["n1"] and pol["n2"] > 0:          # 後半: 現在の推定点の周り（幅 width/2, 仕上げの箱の中）に LHS
        lo2, hi2 = box(pol["est"], pol["w"] / 2, sp)
        lo2, hi2 = np.maximum(lo2, pol["lo"]), np.minimum(hi2, pol["hi"])
        pol["pts"] = np.vstack([pol["pts"], lo2 + _lhs01(pol["n2"], sp.dim, pol["rng"]) * (hi2 - lo2)])
    phi = pol["pts"][i0:i0 + pol["nd"]]
    ev = evaluate(prob, phi, pol["n"], POLISH_RND, np.zeros(len(phi), dtype=np.int64), True)
    pol["X"] = np.vstack([pol["X"], phi])
    pol["y"] = np.concatenate([pol["y"], ev["score"]])
    y = pol["y"]
    fin = np.isfinite(y)
    if not fin.all() and fin.any():                    # 発散した点（−∞）は GP では有限の最小値より下に置く
        y = np.where(fin, y, y[fin].min() - (np.ptp(y[fin]) + 1.0))
    x = gp_argmax(pol["X"], y, pol["lo"], pol["hi"], pol["rng"]) if fin.any() else None
    pol["est"] = pol["X"][int(np.argmax(pol["y"]))].copy() if x is None else np.asarray(x, float)
    return dict(phi=phi, score=ev["score"], cost=int(ev["cost"]), inc_phi=pol["est"].copy(),
                inc_score=float(pol["y"].max()))


# =====================================================================
# random search（同予算: N 粒子で全時刻の評価を budget/(N·T) 回）
# =====================================================================
def random_search(prob, n_eval, lo=None, hi=None, crn=False, search_seed=None, batch=None):
    sp = prob.space
    lo = sp.lo if lo is None else np.asarray(lo, float)
    hi = sp.hi if hi is None else np.asarray(hi, float)
    ss = prob.seed if search_seed is None else search_seed
    rng = np.random.default_rng([ss, 2000])
    phi = lo + rng.random((n_eval, sp.dim)) * (hi - lo)
    ev = evaluate(prob, phi, prob.N, 0, np.arange(n_eval), crn, batch=batch)
    b = int(np.argmax(ev["score"]))
    return dict(phi=phi[b], score=float(ev["score"][b]), cost=ev["cost"], all_phi=phi, all_score=ev["score"])
