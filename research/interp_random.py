"""Nearest-training-label interpolation on the random splits of exp41 (no image data)."""
import json, sys
import numpy as np
from types import SimpleNamespace
from scipy.spatial import cKDTree
sys.path.insert(0, ".")
import exp41_revision as E
from polsar_data import load_scene
out = {}
for sc in E.GF3 + E.CLASSIC:
    _, gt, ncl = load_scene(sc)
    lr, lc = np.nonzero(gt); y = gt[lr, lc].astype(np.int64) - 1
    P = SimpleNamespace(y=y, ncl=ncl, scene=sc, cap_eval=lambda i: i)
    r = []
    for sd in range(3):
        tr, te = E.random_split(P, sd)
        _, i = cKDTree(np.c_[lr[tr], lc[tr]]).query(np.c_[lr[te], lc[te]])
        r.append(E.scores(y[tr][i], y[te], ncl))
    out[sc] = dict(oa=float(np.mean([a for a, _ in r])), aa=float(np.mean([b for _, b in r])), n=3)
    print(sc, out[sc], flush=True)
json.dump(out, open("interp_random_results.json", "w"), indent=1)
