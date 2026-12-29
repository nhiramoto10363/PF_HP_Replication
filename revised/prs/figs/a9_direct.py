"""Re-evaluate all screening candidates in each round with N particles.
The mean over three independent runs defines the candidate ranking for Table 5.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

from .. import run as R
from .. import settings as S
from ..search.core import evaluate

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES


def main(p, reps=3, folders=("w_ablation", "x_main")):
    rows = []
    for g in folders:
        for f in sorted(glob.glob(str(RES / f"{g}_gpu/search_{p}_{S.FIN}_*.json"))):
            r = json.load(open(f)); c = r["cfg"]
            prob, _ = R.make_problem(p, c["seed"], c.get("T"), c.get("t_score", 0))
            H = [h for h in r["history"] if not h.get("polish") and h.get("elim_t")]
            T = max(max(h["elim_t"]) for h in H)
            phi = np.concatenate([np.asarray(h["phi"], float) for h in H])
            ev = evaluate(prob, np.repeat(phi, reps, axis=0), prob.N, 9100, np.tile(np.arange(reps), len(phi)), crn=False, batch=50)
            q_all = np.asarray(ev["score"], float).reshape(len(phi), reps)
            q_all = np.where(np.isfinite(q_all), q_all, -np.inf).mean(1)
            k = 0
            for h in H:
                m = len(h["phi"]); q = q_all[k:k + m]; k += m
                e = np.asarray(h["elim_t"]); b = int(np.argmax(q)); w = int(h["winner"])
                rows.append(dict(seed=c["seed"], round=h["round"], b=b, w=w, kept=bool(e[b] >= T),
                                 drop1=bool(e[b] == e.min() and e[b] < T), loss=float(q[b] - q[w]),
                                 rank_w=int((q > q[w]).sum()), q=q.tolist(), elim=e.tolist()))
            print(p, "seed", c["seed"], "rounds", len(H), flush=True)
    json.dump(rows, open(OUT / f"a9_direct_{p}.json", "w"))
    for nm, sel in (("all", lambda x: True), ("r<3", lambda x: x["round"] < 3), ("3<=r<6", lambda x: 3 <= x["round"] < 6), ("r>=6", lambda x: x["round"] >= 6)):
        xs = [x for x in rows if sel(x)]
        if not xs:
            continue
        L = np.array([x["loss"] for x in xs])
        print(f"{p} {nm:8s} rounds={len(xs)} best kept={np.mean([x['kept'] for x in xs]):.2f} dropped@seg1={np.mean([x['drop1'] for x in xs]):.2f} "
              f"winner=best {np.mean([x['b'] == x['w'] for x in xs]):.2f} winner in top3 {np.mean([x['rank_w'] < 3 for x in xs]):.2f} "
              f"loss med={np.median(L):.1f} p90={np.percentile(L, 90):.1f} max={L.max():.1f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
