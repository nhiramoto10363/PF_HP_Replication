"""Load baseline scores and normalize the cost of each search."""
import collections
import glob
import json
import numpy as np
from . import RES
from .pff_time import style
from .. import settings as S

def load():
    D = collections.defaultdict(lambda: collections.defaultdict(dict))      # D[problem][method][seed]
    K = collections.defaultdict(lambda: collections.defaultdict(dict))      # K[problem][k][seed]（sha_restart）
    for g in ("u_main", "u_main_highd"):
        for f in glob.glob(str(RES / f"{g}_gpu/search_*.json")):
            r = json.load(open(f)); c = r["cfg"]
            D[c["problem"]][c["method"]][c["seed"]] = r
            if c["method"] == "sha_restart":
                K[c["problem"]][10][c["seed"]] = r
    for g in ("u_sha_k", "u_sha_k_highd"):
        for f in glob.glob(str(RES / f"{g}_gpu/search_*.json")):
            r = json.load(open(f)); c = r["cfg"]
            K[c["problem"]][c["budget_rounds"]][c["seed"]] = r
    G = collections.defaultdict(list)
    for f in glob.glob(str(RES / "u_grid_gpu/*.json")):
        r = json.load(open(f))
        if r["cfg"].get("n_div", 1) == 1:
            G[r["cfg"]["problem"]].append(r["score"])
    gbest = {p: float(np.mean(v, 0).max()) for p, v in G.items()}
    return D, K, gbest


def _unit(r):
    """N·T のコスト（予算 = budget_rounds · N·T, sha_restart の k 別ランは budget_rounds = k）。"""
    return r["budget"] / float(r["cfg"].get("budget_rounds", S.K_ROUNDS))
