# -*- coding: utf-8 -*-
"""
粒子数による偏りのモデルと、それを使う PRS（prs_bias）
=========================================================================
小さい粒子数 n では対数尤度の推定が下に偏り、その偏りは φ に依存する（L96 では小 n ほど σ_obs を大きく選ぶ）。
grid_fidelity の解析から、区間ごとのスコア増分（1 ステップあたり）を

    y(φ, n) = α_{ラウンド, 区間} + q(u) + (log n − log N) · β·u,   u = (φ − lo) / (hi − lo)（全域の箱で正規化）

で表す。q は u の 2 次式（定数項は α に吸収される）、偏りの項は u の 1 次式。α は同じラウンド・同じ区間の候補に
共通の項（CRN なので共通の乱数の効果をまとめて消す）。N 粒子での予測は q(u) だけ。

当てはめは 2 段階（ PRS の中のデータでは、偏りを 2 次式にしたり局所のデータだけで推定したりすると係数が
範囲の選び方で大きく変わり予測が安定しなかった。1 次式・全データなら L96 で係数 −3.8〜−8.8（グリッドからの見積もり
約 −3.7）と整合した）:
  段 1  全データで q（2 次）＋ β·u を当てはめ、β を推定する。
  段 2  y から (log n − log N)·β̂·u を引き、次の探索箱を fit_scale 倍（既定 2）に広げた範囲の点だけで q を当てはめ直す
        （q の形は局所的に。では上位 20〜30% で当てはめないと外れた）。データが足りなければ段 1 の q を使う。
データ: 各ラウンドの SH で最初の判定を通った候補の全区間の増分。
重み: 増分の分散 ∝ 1/(n · 区間長) なので重み n · 区間長 の加重最小二乗。

PRS への組み込み:
  1. ラウンドは PRS と同じ（継続あり SH・CRN・箱の更新）。補正が最適点を実際に動かすとき（N での予測の最大点と
     n_eff = 2N/M での予測の最大点が全域の 5% 以上離れる）だけ、予測点を次の箱の中心にする。そうでなければ incumbent。
     （β の有意性 |β|/se で判定する版は、データが増えると小さな β でも有意になり（L63・RW）、大きな β が有意に
     ならないこともあって（L96 seed 1）使えなかった。β の標準誤差は記録だけする。）幅の更新（γ/ψ）は PRS と同じ。
  2. K−2 ラウンドの後、予測点が incumbent から全域の 5% 以上離れていれば、両者を N 粒子・CRN・全時刻で比べて
     良い方を出す（2·N·T）。そうでなければ通常のラウンドをあと 2 回回して incumbent を出す。総予算はどちらも K·N·T。
  → 偏りのない問題（数え直しだけで足りる L63・RW）では PRS とほぼ同じ動きになる。
"""
import numpy as np

from ..engine import evaluate, successive_halving
from .core import WIDTH_FLOOR, box, sample_box


def _feat(u):
    """2 次式の特徴（定数項なし）: u_j, u_j u_k (j ≤ k)。"""
    u = np.atleast_2d(u)
    d = u.shape[1]
    cols = [u[:, j] for j in range(d)]
    cols += [u[:, j] * u[:, k] for j in range(d) for k in range(j, d)]
    return np.column_stack(cols)


def _within(X, y, w, groups):
    """群ごとの加重平均を引く（固定効果を消す）。返り値 (X, y, w, 自由度)。大きさ 1 の群は情報がないので捨てる。"""
    g = {}
    for i, k in enumerate(groups):
        g.setdefault(k, []).append(i)
    keep, Xd, yd, ng = [], X.copy(), y.copy(), 0
    for idx in g.values():
        if len(idx) < 2:
            continue
        idx = np.array(idx)
        ww = w[idx] / w[idx].sum()
        Xd[idx] -= ww @ X[idx]
        yd[idx] -= ww @ y[idx]
        keep.extend(idx.tolist())
        ng += 1
    keep = np.array(keep, dtype=int)
    return Xd[keep], yd[keep], w[keep], len(keep) - ng, keep


def _wls(X, y, w, dof=None):
    """加重最小二乗。dof（固定効果を除いた自由度）を渡すと係数の標準誤差も返す。"""
    sw = np.sqrt(w)
    A, b = X * sw[:, None], y * sw
    coef, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if dof is None:
        return coef, rank
    se = np.full(len(coef), np.inf)
    if rank == len(coef) and dof > len(coef):
        res = b - A @ coef
        s2 = float(res @ res) / (dof - len(coef))
        se = np.sqrt(np.maximum(0.0, np.diag(np.linalg.inv(A.T @ A)) * s2))
    return coef, rank, se


class BiasModel:
    def __init__(self, space, N, min_obs_factor=3, fit_scale=2.0):
        self.lo, self.hi = space.lo, space.hi
        self.logN = np.log(N)
        self.rows = []           # (group, u (d,), n, length, y)
        self.min_obs_factor = min_obs_factor
        self.coef = None         # q の係数（_feat に対応）
        self.beta = None
        self.beta_se = None
        self.local = False

    def significant(self, z=2.0):
        """偏りの係数のどれかが |β|/se > z か（診断用。prs_bias の判定には使わない）。"""
        return self.beta is not None and bool(np.any(np.abs(self.beta) > z * self.beta_se))

    def u(self, phi):
        return (np.asarray(phi, float) - self.lo) / (self.hi - self.lo)

    def add_round(self, rnd, phi, sh, t_score):
        """successive_halving の結果からデータを加える。最初の判定を通った候補だけ。"""
        seg_inc = sh["seg_inc"]
        sched = sh["schedule"]
        passed = ~np.isnan(seg_inc[1]) if len(sched) > 1 else np.ones(len(phi), bool)
        for si, (t0, t1, B, n) in enumerate(sched):
            L = t1 - max(t0, t_score)
            if L <= 0:
                continue
            for c in np.where(passed & ~np.isnan(seg_inc[si]))[0]:
                self.rows.append(((rnd, si), self.u(phi[c]), n, L, seg_inc[si, c] / L))

    def fit(self, lo=None, hi=None):
        """段 1（全データ）と段 2（[lo, hi] の中のデータ）。段 1 ができなければ False。"""
        self.coef = self.beta = self.beta_se = None
        self.local = False
        if not self.rows:
            return False
        groups = [r[0] for r in self.rows]
        U = np.array([r[1] for r in self.rows])
        ln = np.log([r[2] for r in self.rows]) - self.logN
        w = np.array([r[2] * r[3] for r in self.rows], float)
        y = np.array([r[4] for r in self.rows])
        F = _feat(U)
        k, d = F.shape[1], U.shape[1]
        # 段 1
        X = np.hstack([F, U * ln[:, None]])
        Xd, yd, wd, dof, keep = _within(X, y, w, groups)
        if dof < self.min_obs_factor * X.shape[1]:
            return False
        c1, rank, se1 = _wls(Xd, yd, wd, dof)
        if rank < X.shape[1]:
            return False
        self.beta = c1[k:]
        self.beta_se = se1[k:]
        self.coef = c1[:k]
        self.U_used = U[keep]
        self.n_used = len(keep)
        # 段 2
        if lo is not None:
            ul, uh = self.u(lo) - 1e-12, self.u(hi) + 1e-12
            m = np.all((U >= ul) & (U <= uh), axis=1)
            yc = y - ln * (U @ self.beta)
            sel = np.where(m)[0]
            if len(sel) > 0:
                Fd, ycd, wd2, dof2, keep2 = _within(F[sel], yc[sel], w[sel], [groups[i] for i in sel])
                if dof2 >= self.min_obs_factor * k:
                    c2, rank2 = _wls(Fd, ycd, wd2)
                    if rank2 == k:
                        self.coef = c2
                        self.U_used = U[sel][keep2]
                        self.n_used = len(keep2)
                        self.local = True
        return True

    def predict(self, phi, n=None):
        """1 ステップあたりのスコア（α を除く）。n=None なら N 粒子での予測 q(u)。"""
        uu = np.atleast_2d(self.u(phi))
        q = _feat(uu) @ self.coef
        if n is None:
            return q
        return q + (np.log(n) - self.logN) * (uu @ self.beta)

    def argmax(self, lo, hi, rng, n_points=4096, n=None):
        """箱 [lo, hi] と当てはめに使ったデータの範囲の共通部分で、n 粒子での予測（n=None なら N）を最大にする点
        （乱数点の中の最良）。"""
        ul = np.maximum(self.u(lo), self.U_used.min(0))
        uh = np.minimum(self.u(hi), self.U_used.max(0))
        if np.any(uh <= ul):
            return None
        U = ul + rng.random((n_points, len(ul))) * (uh - ul)
        phi = self.lo + U * (self.hi - self.lo)
        return phi[int(np.argmax(self.predict(phi, n)))]


def prs_bias(prob, center0, width0, M=16, K=10, eta=0.5, gamma=0.5, psi=1.2, sampling="lhs", crn=True,
             n_final=2, fit_scale=2.0, shift_min=0.05, final_gap=0.05, n_eff_factor=2.0, search_seed=None,
             verbose=False):
    """偏りの補正つき PRS。総予算は PRS と同じ K·N·T。判定はどちらも全域の箱で正規化した距離（どれかの軸で）。
    - 補正が最適点を実際に動かすときだけ予測点を箱の中心にする: N での予測の最大点と、n_eff = n_eff_factor·N/M
      （補正なしの PRS が実際に狙う粒子数）での予測の最大点が shift_min 以上離れていれば予測点、
      そうでなければ incumbent（PRS と同じ）。
    - K−n_final ラウンドの後、予測点が incumbent から final_gap 以上離れているときだけ、予測点と incumbent を
      N 粒子・CRN・全時刻で比べる（n_final·N·T）。そうでなければ通常のラウンドをあと n_final 回。"""
    sp = prob.space
    center = np.asarray(center0, dtype=float).copy()
    width = np.asarray(width0, dtype=float).copy()
    ss = prob.seed if search_seed is None else search_seed
    bm = BiasModel(sp, prob.N)
    inc_phi, inc_score, pred = None, -np.inf, None
    hist, cost = [], 0
    final = dict(done=False)
    span = sp.hi - sp.lo
    n_eff = max(1, int(n_eff_factor * prob.N / M))
    for k in range(K):
        if k == K - n_final and pred is not None and np.any(np.abs(pred - inc_phi) > final_gap * span):
            cands = np.array([inc_phi, pred])
            ev = evaluate(prob, cands, prob.N, 8000, [0, 1], crn=True)
            cost += ev["cost"]
            j = int(np.argmax(ev["score"]))
            final = dict(done=True, cands=cands, score=ev["score"], chosen=j)
            if verbose:
                print(f"[final] inc {np.round(inc_phi,4)} vs pred {np.round(pred,4)}: {np.round(ev['score'],1)}")
            return dict(phi=cands[j].copy(), score=float(ev["score"][j]), cost=int(cost), history=hist, final=final)
        rng = np.random.default_rng([ss, 1000 + k])
        lo, hi = box(center, width, sp)
        phi = sample_box(lo, hi, M, rng, sampling)
        r = successive_halving(prob, phi, k, eta=eta, crn=crn)
        bm.add_round(k, phi, r, prob.t_score)
        w = r["winner"]
        win_phi, win_score = phi[w], float(r["score"][w])
        improved = inc_phi is None or win_score > inc_score
        if improved:
            inc_phi, inc_score = win_phi.copy(), win_score
        cost += r["cost"]
        width = np.maximum(WIDTH_FLOOR, width * (gamma if improved else psi))
        # 予測: 全データで β、次の箱の fit_scale 倍の範囲で q を当てはめ、次の箱の中で最大化。β が有意なときだけ使う
        nlo, nhi = box(sp.clip(inc_phi), width, sp)
        flo, fhi = box(sp.clip(inc_phi), fit_scale * width, sp)
        fitted = bm.fit(flo, fhi)
        pred, sig = None, False
        if fitted:
            pN = bm.argmax(nlo, nhi, np.random.default_rng([ss, 5000 + k]), n=None)
            pe = bm.argmax(nlo, nhi, np.random.default_rng([ss, 5000 + k]), n=n_eff)
            sig = pN is not None and pe is not None and bool(np.any(np.abs(pN - pe) > shift_min * span))
            pred = pN if sig else None
        center = sp.clip(pred) if pred is not None else sp.clip(inc_phi)
        hist.append(dict(round=k, lo=lo, hi=hi, phi=phi, score=r["score"], winner=w, win_phi=win_phi,
                         win_score=win_score, improved=improved, inc_phi=inc_phi.copy(), inc_score=inc_score,
                         cost=r["cost"], elim_t=r["elim_t"], pred=None if pred is None else pred.copy(),
                         n_fit=getattr(bm, "n_used", 0) if fitted else 0,
                         beta=None if bm.beta is None else bm.beta.copy(),
                         beta_se=None if bm.beta_se is None else bm.beta_se.copy(), sig=bool(sig), local=bm.local))
        if verbose:
            print(f"[round {k+1}] winner {np.round(win_phi,4)} {win_score:.1f} {'+' if improved else '.'} "
                  f"inc {np.round(inc_phi,4)} pred {None if pred is None else np.round(pred,4)}")
    return dict(phi=inc_phi.copy(), score=float(inc_score), cost=int(cost), history=hist, final=final)
