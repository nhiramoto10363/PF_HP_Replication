# -*- coding: utf-8 -*-
"""
フィルタ（モデルから独立）
==========================
フィルタは make_*(model) で作り、次の形の step を持つ:
  step(X, P, y, t, kbf, kbr) -> (score (B,), est (B, D))
    X   (B, n, D)  B 個の候補の粒子（その場で更新）。全候補で n は同じ（PRS の各区間・各段で成り立つ）
    P   (B, k)     候補ごとのハイパーパラメータ
    y   (D,)       時刻 t の観測
    kbf, kbr (B,)  候補ごとの乱数の基点（予報ノイズ用・リサンプリング用, rng.key_base）。CRN なら全候補で同じ値
    score          時刻 t のスコアの増分（bootstrap PF は対数周辺尤度の増分 log mean w）
    est            フィルタ平均（RMSE 用）

bootstrap PF の手順は旧 src/pf_kernel.py と同じ: 予報 → 重み → logmeanexp → 重み付き平均 →
第 1 成分で並べてから systematic リサンプリング（CRN の結合を保つ, Malik & Pitt 2011 / Deligiannidis+2018）。
"""
import numpy as np
from numba import njit, prange

from . import rng as R


def _propagate_factory(model, parallel):
    forecast, loglik = model.forecast, model.loglik
    nz = model.n_noise
    time_base, part_base, fill_normals = R.time_base, R.part_base, R.fill_normals

    @njit(parallel=parallel)
    def propagate(X, P, y, t, kbf, ll):
        # 粒子 i ごとに並列。候補 b のキーが直前の候補と同じなら乱数を作り直さない（CRN では粒子ごとに 1 回）。
        B, n, D = X.shape
        for i in prange(n):
            z = np.empty(nz)
            work = np.empty(D)
            for b in range(B):
                if b == 0 or kbf[b] != kbf[b - 1]:
                    fill_normals(part_base(time_base(kbf[b], t), i), z)
                forecast(X[b, i], z, P[b], work)
                v = loglik(X[b, i], y, P[b])
                ll[b, i] = v if v == v else -np.inf               # 発散した粒子（NaN）は重み 0

    return propagate


@njit
def _finish_one(Xb, llb, u):
    """1 候補分: logmeanexp・重み付き平均・第 1 成分で並べた systematic リサンプリング（逐次）。"""
    n, D = Xb.shape
    m = llb[0]
    for i in range(1, n):
        if llb[i] > m:
            m = llb[i]
    est = np.zeros(D)
    if not np.isfinite(m):
        return -np.inf, est
    w = np.empty(n)
    s = 0.0
    for i in range(n):
        w[i] = np.exp(llb[i] - m)
        s += w[i]
    for i in range(n):
        wi = w[i] / s
        for d in range(D):
            est[d] += wi * Xb[i, d]
    val = np.empty(n)
    for i in range(n):
        val[i] = Xb[i, 0]
    order = np.argsort(val)
    Xn = np.empty((n, D))
    k = 0
    cum = w[order[0]] / s
    for j in range(n):
        pos = (u + j) / n
        while cum < pos and k < n - 1:
            k += 1
            cum += w[order[k]] / s
        src = order[k]
        for d in range(D):
            Xn[j, d] = Xb[src, d]
    for j in range(n):
        for d in range(D):
            Xb[j, d] = Xn[j, d]
    return m + np.log(s / n), est


def _finish_factory(parallel):
    time_base, uniform = R.time_base, R.uniform

    @njit(parallel=parallel)
    def finish(X, ll, t, kbr, score, est):
        B = X.shape[0]
        for b in prange(B):
            u = uniform(time_base(kbr[b], t), 0)
            sc, e = _finish_one(X[b], ll[b], u)
            score[b] = sc
            for d in range(e.shape[0]):
                est[b, d] = e[d]

    return finish


class BootstrapPF:
    """bootstrap PF。ハイパーパラメータはモデルのもの（p = model.param_names）だけ。"""
    name = "bootstrap"

    def __init__(self, model, parallel=None):
        self.model = model
        par = model.parallel if parallel is None else parallel
        self._prop = _propagate_factory(model, par)
        self._fin = _finish_factory(par)
        self.param_names = tuple(model.param_names)

    def step(self, X, P, y, t, kbf, kbr):
        B, n, D = X.shape
        ll = np.empty((B, n))
        score = np.empty(B)
        est = np.empty((B, D))
        self._prop(X, P, y, t, kbf, ll)
        self._fin(X, ll, t, kbr, score, est)
        return score, est


# =====================================================================
# 局所化 PF（LPF, Crisan & Fausti 2025, arXiv:2507.07103 の Algorithm 5・7・8 を 1 次元の周期領域に）
# =====================================================================
_K_JIT = np.uint64(0x5BD1E9955BD1E995)


def _lpf_spec(model):
    """LPF が使うモデルの情報。周期的な 1 次元格子（ncell 点）の各点に nvar 個の変数（成分の番号 = v·ncell + 点）。
    観測 s は点 ocell[s] の変数から作る: okind 0 = 変数 0、1 = 変数 1 / 変数 0、2 = 変数 2 / 変数 0（modRSW の h, u = hu/h, r = hr/h）、
    3 = |変数 0|、4 = exp(変数 0 / 6)（L96 の非線形観測）。
    観測の値は y[oy[s]]、誤差の標準偏差は osig[s]·P[b, 1]。jsc (D,) は jitter の成分ごとの倍率。
    L96: ncell = D, nvar = 1, 観測は obs_idx の成分そのもの（osig = 1, jsc = 1, 以前の実装とビット単位で同じ計算）。"""
    if "lpf" in model.meta:
        return model.meta["lpf"]
    assert "obs_idx" in model.meta and model.meta.get("periodic"), "LPF は周期的な格子のモデル用"
    oi = np.asarray(model.meta["obs_idx"], dtype=np.int64)
    kind = {"id": 0, "abs": 3, "exp": 4}[model.meta.get("obs_op", "id")]
    return dict(ncell=model.dim, nvar=1, ocell=oi, okind=np.full(len(oi), kind, np.int64), oy=oi.copy(),
                osig=np.ones(len(oi)), jsc=np.ones(model.dim))


def _lpf_blocks(ncell, ocell, n_loc, overlap, nvar=1):
    """周期領域 [0, ncell) を n_loc 個のブロックに分ける。ブロック j = [j c − o, (j+1) c + o)（c = ncell / n_loc, o = overlap）。
    返り値: bidx (n_loc, nvar·Lb) ブロックの成分（局所番号 v·Lb + k ↔ 成分 v·ncell + 点）、dist (n_loc, n_obs) 観測の点から
    ブロックまでの距離（中なら 0）、inpos (n_loc, n_obs) 観測の点のブロック内の位置 k（外なら −1）、
    つなぎ合わせの (mj, mpos, mw) (D, 2)（成分ごと, D = nvar·ncell）。"""
    c = ncell // n_loc
    assert c * n_loc == ncell and 0 <= overlap and 2 * overlap <= c, (ncell, n_loc, overlap)
    Lb = c + 2 * overlap
    cells = np.array([[(j * c - overlap + k) % ncell for k in range(Lb)] for j in range(n_loc)], dtype=np.int64)
    bidx = np.concatenate([cells + v * ncell for v in range(nvar)], axis=1)
    nob = len(ocell)
    dist = np.zeros((n_loc, nob)); inpos = -np.ones((n_loc, nob), dtype=np.int64)
    for j in range(n_loc):
        pos = {int(g): k for k, g in enumerate(cells[j])}
        lo, hi = j * c - overlap, (j + 1) * c + overlap - 1          # ブロックの両端（周期の展開前）
        for s, g in enumerate(ocell):
            if int(g) in pos:
                inpos[j, s] = pos[int(g)]
            else:
                dist[j, s] = min(min(abs(g - lo), ncell - abs(g - lo)), min(abs(g - hi), ncell - abs(g - hi)))
    # つなぎ合わせ: 重なりのない部分はそのブロック、重なり [(j+1)c − o, (j+1)c + o) は西（j）から東（j+1）へ線形補間
    mj = np.zeros((ncell, 2), dtype=np.int64); mpos = np.zeros((ncell, 2), dtype=np.int64); mw = np.zeros((ncell, 2))
    # ブロック j の局所番号 k ↔ 点 j c − o + k。西の重なり k ∈ [0, 2o)、重なりのない部分 k ∈ [2o, c)、東の重なり k ∈ [c, c + 2o)
    for j in range(n_loc):
        for k in range(2 * overlap, c):
            g = cells[j, k]
            mj[g] = (j, j); mpos[g] = (k, k); mw[g] = (1.0, 0.0)
    for j in range(n_loc):
        e = (j + 1) % n_loc
        for q in range(2 * overlap):                              # j と東隣 e の重なりの q 番目の点
            g = ((j + 1) * c - overlap + q) % ncell
            a = (q + 0.5) / (2 * overlap)                         # 東の重み
            mj[g] = (j, e); mpos[g] = (c + q, q); mw[g] = (1.0 - a, a)
    MJ = np.concatenate([mj] * nvar); MW = np.concatenate([mw] * nvar)
    MP = np.concatenate([mpos + v * Lb for v in range(nvar)])
    return bidx, dist, inpos, MJ, MP, MW


@njit(inline='always')
def _opred(kind, a0, a1, a2):
    """観測の予測値（okind）。変数 0 が 0 以下なら u・r は 0 に（発散した粒子の重みは予報の段階で 0）。"""
    if a0 != a0:                 # 壊れた粒子（modrsw.MAX_SUB で NaN）: 大きな値で重みをほぼ 0 に（NaN を重みに入れない）
        return 1.0e3
    if kind == 0:
        return a0
    if kind == 3:                # |x| 観測（L96, Data/Lorenz96_abs）
        return abs(a0)
    if kind == 4:                # exp(x/6) 観測（L96, Data/Lorenz96_exp）
        return np.exp(a0 / 6.0)
    if a0 <= 0.0:
        return 0.0
    return (a1 if kind == 1 else a2) / a0


def _lpf_analysis_factory(parallel, n_loc, max_temp, ncell, nvar, log_alpha=False):
    time_base, part_base, uniform, normal_at = R.time_base, R.part_base, R.uniform, R.normal_at

    @njit
    def _ess_frac(L, phi):
        n = L.shape[0]
        m = L[0]
        for i in range(1, n):
            if L[i] > m:
                m = L[i]
        s1 = 0.0; s2 = 0.0
        for i in range(n):
            w = np.exp(phi * (L[i] - m))
            s1 += w; s2 += w * w
        return s1 * s1 / s2

    @njit(parallel=parallel)
    def analysis(X, P, y, t, kbr, bidx, dist, inpos, ocell, okind, oy, osig, jsc, ness, Xloc, ntemp):
        B, n, D = X.shape
        nob = ocell.shape[0]
        Lb = bidx.shape[1]
        Lc = Lb // nvar                                          # ブロックの点の数
        for q in prange(B * n_loc):
            b = q // n_loc
            j = q - b * n_loc
            sd, jit, alpha = P[b, 1], P[b, 2], (10.0 ** P[b, 3] if log_alpha else P[b, 3])
            nes = P[b, 4] * ness                                 # 目標の ESS = ess_frac（候補ごと）× 粒子数（ness = n）
            iv = 1.0 / (sd * sd)
            Xl = np.empty((n, Lb))
            for i in range(n):
                for k in range(Lb):
                    Xl[i, k] = X[b, i, bidx[j, k]]
            # ブロック外の観測の項（全体の予報アンサンブルで計算し、リサンプリングでは親から受け継ぐ）
            out = np.zeros(n)
            for s in range(nob):
                if inpos[j, s] < 0:
                    rho = np.exp(-alpha * dist[j, s])
                    g = ocell[s]
                    kd = okind[s]
                    ivs = iv / (osig[s] * osig[s])
                    for i in range(n):
                        a1 = X[b, i, ncell + g] if nvar > 1 else 0.0
                        a2 = X[b, i, 2 * ncell + g] if nvar > 2 else 0.0
                        d = _opred(kd, X[b, i, g], a1, a2) - y[oy[s]]
                        out[i] -= 0.5 * rho * d * d * ivs
            L = np.empty(n)
            r = 1.0
            it = 0
            tb = time_base(kbr[b], t)
            tj = time_base(kbr[b] ^ _K_JIT, t)
            src = np.empty(n, dtype=np.int64)
            w = np.empty(n)
            Xn = np.empty((n, Lb))
            on = np.empty(n)
            while True:
                for i in range(n):                                 # L = ブロック内の観測の項 + ブロック外の項
                    v = out[i]
                    for s in range(nob):
                        k = inpos[j, s]
                        if k >= 0:
                            a1 = Xl[i, Lc + k] if nvar > 1 else 0.0
                            a2 = Xl[i, 2 * Lc + k] if nvar > 2 else 0.0
                            d = _opred(okind[s], Xl[i, k], a1, a2) - y[oy[s]]
                            v -= 0.5 * d * d * (iv / (osig[s] * osig[s]))
                    L[i] = v
                # 温度: 残り r を一度に使えるなら使う。だめなら ESS = ness となる φ を二分法で
                if _ess_frac(L, r) >= nes or it >= max_temp - 1:
                    phi = r
                else:
                    a, c = 0.0, r
                    for _ in range(40):
                        mdl = 0.5 * (a + c)
                        if _ess_frac(L, mdl) >= nes:
                            a = mdl
                        else:
                            c = mdl
                    phi = max(a, 1e-12)
                # 重み（ブロックの中心部の最初の点で並べてから systematic リサンプリング, CRN の結合を保つ）
                m = L[0]
                for i in range(1, n):
                    if L[i] > m:
                        m = L[i]
                sw = 0.0
                for i in range(n):
                    w[i] = np.exp(phi * (L[i] - m))
                    sw += w[i]
                key = np.empty(n)
                k0 = (Lc - 1) // 2
                for i in range(n):
                    key[i] = Xl[i, k0]
                order = np.argsort(key)
                u = uniform(part_base(tb, 1000003 + j), it)
                kk = 0
                cum = w[order[0]] / sw
                for jj in range(n):
                    pos = (u + jj) / n
                    while cum < pos and kk < n - 1:
                        kk += 1
                        cum += w[order[kk]] / sw
                    src[jj] = order[kk]
                for jj in range(n):
                    sr = src[jj]
                    child = jj > 0 and src[jj - 1] == sr           # 並べた順なので同じ親の複製は連続する
                    on[jj] = out[sr]
                    if child and jit > 0.0:
                        base = part_base(tj, (j * max_temp + it) * n + jj)
                        for k in range(Lb):
                            Xn[jj, k] = Xl[sr, k] + jit * jsc[bidx[j, k]] * normal_at(base, k)
                    else:
                        for k in range(Lb):
                            Xn[jj, k] = Xl[sr, k]
                for i in range(n):
                    out[i] = on[i]
                    for k in range(Lb):
                        Xl[i, k] = Xn[i, k]
                it += 1
                r -= phi
                if r <= 1e-12:
                    break
            ntemp[b, j] = it
            for i in range(n):
                for k in range(Lb):
                    Xloc[b, j, i, k] = Xl[i, k]

    return analysis


def _lpf_merge_factory(parallel):
    @njit(parallel=parallel)
    def merge(X, Xloc, mj, mpos, mw, est):
        B, n, D = X.shape
        for i in prange(n):
            for b in range(B):
                for d in range(D):
                    X[b, i, d] = mw[d, 0] * Xloc[b, mj[d, 0], i, mpos[d, 0]] + mw[d, 1] * Xloc[b, mj[d, 1], i, mpos[d, 1]]
        for b in range(B):
            for d in range(D):
                s = 0.0
                for i in range(n):
                    s += X[b, i, d]
                est[b, d] = s / n

    return merge


@njit
def _logmeanexp_rows(ll, score):
    B, n = ll.shape
    for b in range(B):
        m = ll[b, 0]
        for i in range(1, n):
            if ll[b, i] > m:
                m = ll[b, i]
        if not np.isfinite(m):
            score[b] = -np.inf
            continue
        s = 0.0
        for i in range(n):
            s += np.exp(ll[b, i] - m)
        score[b] = m + np.log(s / n)


class LocalPF:
    """局所化 PF（Crisan & Fausti 2025）。周期的な 1 次元格子で、観測は成分そのもの + ガウス雑音（model.meta["obs_idx"]）。
    ハイパーパラメータ p = (モデルのもの..., jit, alpha)。jit = 複製された粒子に加える摂動の標準偏差（roughening, Algorithm 4。
    成分ごとに独立な正規乱数）、alpha = ブロック外の観測の重み exp(−alpha·距離)（式 15）。
    スコアは予測スコア: 解析前の予報アンサンブル（重みは一様）での観測の予測密度 log mean_i p(y_t | x_t^i)。
    原論文との違い（実装上の選択）:
      - 毎時刻、全体の ESS によらず各ブロックで温度づけ＋リサンプリングを行う（重みを次の時刻に持ち越さない）。
        Algorithm 5 で ESS ≥ Ness のときの「そのままリサンプリング」に当たる。
      - ブロック外の観測の項は解析前の全体のアンサンブルで計算し、リサンプリングでは親の値を受け継ぐ（論文の選択肢 1 の解釈）。
      - 温度づけの回数は max_temp で打ち切る（最後は残りの温度を一度に使う）。"""
    name = "lpf"

    def __init__(self, model, n_loc=4, overlap=2, ess_frac=0.8, max_temp=30, jit=0.1, alpha=0.5, parallel=None,
                 sys=None, obs=None, log_alpha=False):
        assert tuple(model.param_names[:2]) == ("sys", "obs")
        self.log_alpha = bool(log_alpha)
        self.model = model
        par = model.parallel if parallel is None else parallel
        self.n_loc, self.ess_frac, self.max_temp = int(n_loc), float(ess_frac), int(max_temp)
        sp = self.spec = _lpf_spec(model)
        (self.bidx, self.dist, self.inpos, self.mj, self.mpos, self.mw) = _lpf_blocks(
            sp["ncell"], np.asarray(sp["ocell"], np.int64), self.n_loc, int(overlap), sp["nvar"])
        self._oargs = tuple(np.ascontiguousarray(sp[k]) for k in ("ocell", "okind", "oy", "osig", "jsc"))
        self._prop = _propagate_factory(model, par)
        self._ana = _lpf_analysis_factory(par, self.n_loc, self.max_temp, int(sp["ncell"]), int(sp["nvar"]),
                                          self.log_alpha)
        self._merge = _lpf_merge_factory(par)
        # log_alpha=True: 探索するのは log10 α（パラメータ名 "log_alpha", カーネルは 10^P で使う）
        an = "log_alpha" if self.log_alpha else "alpha"
        # ess_frac（温度づけの目標 ESS / n）も候補ごとのパラメータ（既定はコンストラクタの値, 探索しなければ従来と同じ計算）
        self.param_names = tuple(model.param_names) + ("jit", an, "ess_frac")
        self.defaults = {"jit": float(jit), an: float(np.log10(alpha) if self.log_alpha else alpha),
                         "ess_frac": float(ess_frac)}
        for nm_, v_ in (("sys", sys), ("obs", obs)):          # 探索しないときの固定値（modRSW の κ など）
            if v_ is not None:
                self.defaults[nm_] = float(v_)
        self.last_ntemp = None

    def step(self, X, P, y, t, kbf, kbr):
        B, n, D = X.shape
        ll = np.empty((B, n))
        score = np.empty(B)
        est = np.empty((B, D))
        self._prop(X, P, y, t, kbf, ll)
        _logmeanexp_rows(ll, score)
        Xloc = np.empty((B, self.n_loc, n, self.bidx.shape[1]))
        ntemp = np.zeros((B, self.n_loc), dtype=np.int64)
        self._ana(X, P, y, t, kbr, self.bidx, self.dist, self.inpos, *self._oargs,
                  float(n), Xloc, ntemp)
        self._merge(X, Xloc, self.mj, self.mpos, self.mw, est)
        self.last_ntemp = ntemp
        return score, est


# =====================================================================
# particle flow filter（PFF, Hu & van Leeuwen 2021 QJRMS 147:2352, Algorithm 1。Pulido & van Leeuwen 2019 の MPF の発展）
# =====================================================================
def _pff_factory(model, parallel, n_iter, ds_fac, ds_patience, max_move):
    D = model.dim
    stride = int(model.meta.get("obs_stride", 1))
    ABS = model.meta.get("obs_op", "id") == "abs"
    EXP = model.meta.get("obs_op", "id") == "exp"

    @njit(parallel=parallel)
    def analysis(X, P, y, est, ds_last):
        """X (B, n, D) の予報アンサンブルを、カーネル（行列値, 成分ごとの幅 α B_dd）の flow で事後分布へ動かす（重みは等しいまま）。
        事前分布はガウス（予報アンサンブルの平均・共分散を周期距離のガウス関数 exp(−(d/r_in)²) で局所化）、D = B（準ニュートン）。
        刻み Δs は 10^log_ds から: flow の大きさが増えたら ÷ds_fac、ds_patience 回続けて減ったら ×ds_fac（Hu & van Leeuwen 2021 §2.4）。反復は n_iter 回で固定。"""
        B_, n, _ = X.shape
        for b in prange(B_):
            so = P[b, 1]
            alpha = 10.0 ** P[b, 2]
            rin = P[b, 3]
            ds = 10.0 ** P[b, 4]                                 # 刻みの初期値 Δs0
            iv = 1.0 / (so * so)
            Xb = X[b]
            mean = np.zeros(D)
            for i in range(n):
                for d in range(D):
                    mean[d] += Xb[i, d]
            mean /= n
            Bm = np.zeros((D, D))
            for i in range(n):
                for p_ in range(D):
                    a = Xb[i, p_] - mean[p_]
                    for q in range(D):
                        Bm[p_, q] += a * (Xb[i, q] - mean[q])
            tr = 0.0
            for p_ in range(D):
                for q in range(D):
                    dd = abs(p_ - q)
                    dd = min(dd, D - dd)
                    Bm[p_, q] *= np.exp(-(dd / rin) ** 2) / (n - 1)
                tr += Bm[p_, p_]
            for p_ in range(D):
                Bm[p_, p_] += 1e-6 * tr / D                      # 数値的な安定化（対角に平均分散の 1e-6）
            ok = True
            for p_ in range(D):
                for q in range(D):
                    if not np.isfinite(Bm[p_, q]):
                        ok = False
            if not ok:                                           # 予報が発散した候補: 解析しない
                ds_last[b] = np.nan
                for d in range(D):
                    est[b, d] = np.nan
                continue
            Binv = np.linalg.inv(Bm)
            wd = np.empty(D)
            for d in range(D):
                wd[d] = alpha * Bm[d, d]
            G = np.empty((n, D))
            Fr = np.empty((n, D))
            dx = np.empty(D)
            prev = np.inf
            cnt = 0
            for it in range(n_iter):
                for i in range(n):                              # ∇log p(x_i | y) = Hᵀ R⁻¹ (y − h(x_i)) − B⁻¹ (x_i − x̄)
                    for d in range(D):
                        dx[d] = Xb[i, d] - mean[d]
                    for d in range(D):
                        g = 0.0
                        for q in range(D):
                            g -= Binv[d, q] * dx[q]
                        if d % stride == 0:
                            xv = Xb[i, d]
                            if ABS:
                                g += (1.0 if xv >= 0.0 else -1.0) * (y[d] - abs(xv)) * iv
                            elif EXP:
                                h = np.exp(xv / 6.0)
                                g += (h / 6.0) * (y[d] - h) * iv
                            else:
                                g += (y[d] - xv) * iv
                        G[i, d] = g
                for j in range(n):                              # (1/n) Σ_i [K_d(x_i, x_j) g_i,d + ∂K/∂x_i,d]
                    for d in range(D):
                        acc = 0.0
                        xj = Xb[j, d]
                        for i in range(n):
                            df = Xb[i, d] - xj
                            k = np.exp(-0.5 * df * df / wd[d])
                            acc += k * (G[i, d] - df / wd[d])
                        Fr[j, d] = acc / n
                nrm = 0.0
                for j in range(n):                              # f_j = B · (上の積分)
                    for d in range(D):
                        f = 0.0
                        for q in range(D):
                            f += Bm[d, q] * Fr[j, q]
                        G[j, d] = f
                        nrm += f * f
                if not np.isfinite(nrm):                         # 発散: 動かさずに打ち切る（その候補のスコアが悪くなるだけにする）
                    break
                if ds * np.sqrt(nrm / (n * D)) > max_move:      # 1 回の移動（RMS）が大きすぎる: 動かさずに刻みを縮める
                    ds /= ds_fac
                    cnt = 0
                    continue
                if nrm > prev:
                    ds /= ds_fac
                    cnt = 0
                else:
                    cnt += 1
                    if cnt >= ds_patience:
                        ds *= ds_fac
                        cnt = 0
                prev = nrm
                for j in range(n):
                    for d in range(D):
                        Xb[j, d] += ds * G[j, d]
            ds_last[b] = ds
            for d in range(D):
                s_ = 0.0
                for i in range(n):
                    s_ += Xb[i, d]
                est[b, d] = s_ / n

    return analysis


class PFF:
    """particle flow filter（Hu & van Leeuwen 2021）。等重み・リサンプリングなし。スコアは予測スコア
    log mean_i p(y_t | x_t^i)（解析前の予報アンサンブル, LPF と同じ）。
    ハイパーパラメータ p = (sys, obs, log_alpha, r_in, log_ds): log_alpha = log10 カーネル幅の倍率 α、r_in = 事前共分散の局所化の長さ、
    log_ds = log10 疑似時間の刻みの初期値 Δs0（その後は適応）。探索しないものは defaults の値。反復回数 n_iter は固定（設定）。
    計算量: 1 反復 O(n² D + n D²)。予算は計算時間のモデル step_cost(n)で数える。"""
    name = "pff"

    def __init__(self, model, sys=None, obs=None, log_alpha=-2.0, r_in=4.0, log_ds=float(np.log10(0.05)), n_iter=100,
                 ds_fac=1.4, ds_patience=20, max_move=1.0, cost=None, parallel=None):
        assert model.meta.get("periodic")
        self.model = model
        par = model.parallel if parallel is None else parallel
        self.n_iter, self.ds_fac, self.ds_patience = int(n_iter), float(ds_fac), int(ds_patience)
        ts, to = model.true_params()
        self._prop = _propagate_factory(model, par)
        self.max_move = float(max_move)
        self._ana = _pff_factory(model, par, self.n_iter, self.ds_fac, self.ds_patience, self.max_move)
        self.param_names = tuple(model.param_names) + ("log_alpha", "r_in", "log_ds")
        self.defaults = dict(sys=ts if sys is None else float(sys), obs=to if obs is None else float(obs),
                             log_alpha=float(log_alpha), r_in=float(r_in), log_ds=float(log_ds))
        self.cost_coef = cost                    # (c0, c1, c2): 1 候補 1 時刻の計算時間 = c0 + c1 n + c2 n²（整数の単位）
        self.last_ds = None

    def step_cost(self, n):
        c0, c1, c2 = self.cost_coef
        return int(round(c0 + c1 * n + c2 * n * n))

    def step(self, X, P, y, t, kbf, kbr):
        B, n, D = X.shape
        ll = np.empty((B, n))
        score = np.empty(B)
        est = np.empty((B, D))
        self._prop(X, P, y, t, kbf, ll)
        _logmeanexp_rows(ll, score)
        ds = np.empty(B)
        self._ana(X, P, y, est, ds)
        self.last_ds = ds
        return score, est


FILTERS = {"bootstrap": BootstrapPF, "lpf": LocalPF, "pff": PFF}


def get_filter(name, model, gpu=False, **kw):
    """gpu=True なら GPU 版（prs/gpu.py, 同じ手順を fp32 で）。"""
    if gpu:
        if name == "enkf":                     # EnKF は GPU 版のみ（prs/enkf.py）
            from .enkf import GpuEnKF
            return GpuEnKF(model, **kw)
        from .gpu import GPU_FILTERS
        return GPU_FILTERS[name](model, **kw)
    assert name != "enkf", "EnKF は GPU 版のみ（--backend gpu）"
    return FILTERS[name](model, **kw)
