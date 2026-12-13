"""Exp. 44 - every method on the block-and-buffer partition, all six scenes.

The GF-3 scenes were evaluated on a random split only. A nearest-training-label
interpolation that never looks at the image beats every network there on two of
the three scenes, so absolute accuracies on that split say little. This runs the
GF-3 scenes on the partition used for the airborne scenes (exp41 part_disjoint:
same split function, same sampling, ten partitions shared by all methods) and
fills the methods that were missing on the airborne scenes.

Block sizes were fixed before any accuracy was computed, by scene size: 128 for
Guangzhou and Shanghai (San Francisco has 128), 160 for Beijing (as
Oberpfaffenhofen).

"interp" is the interpolation baseline: label of the nearest training pixel.
Resumable per seed into exp44_results.json.
Usage: python exp44_disjoint_all.py [interp|gf3|classic]
"""
import numpy as np, torch, torch.nn as nn, json, os, sys, time
sys.path.insert(0, ".")
import exp41_revision as E
from scipy.spatial import cKDTree
from disjoint import block_buffer_split, verify_no_overlap
from polsar_data import load_scene
from pipe_ms import MSPipe
from exp27_oac import OACPipe
from exp38_rollinv import InvPipe, RealCNN
from cvmsatvit import CVMsAtViT

BLOCK = dict(E.BLOCK, air_gz=128, air_sh=128, air_bj=160)
STORE = "exp44_results.json"
R = json.load(open(STORE)) if os.path.exists(STORE) else {}
N = 10


class RollPipe(InvPipe):
    def grab(s, r, c, th=None):
        return super().grab(r, c, th), None


class Real(RealCNN):
    def forward(s, x, _):
        return super().forward(x)


_build = E.build
E.build = lambda kind, ncl, st: {"roll": lambda: Real(ncl),
                                 "msat": lambda: CVMsAtViT(ncl, cin=7)}.get(
    kind, lambda: _build(kind, ncl, st))()

kw = dict(norm="equivariant", eval_cap=150_000)
PIPE = {"plain": lambda sc: MSPipe(sc, **kw), "oacfix": lambda sc: E.OACFixPipe(sc, **kw),
        "oacmean": lambda sc: OACPipe(sc, oac="smooth", **kw),
        "raw": lambda sc: E.RawPipe(sc, **kw), "roll": lambda sc: RollPipe(sc, **kw)}
OLD = [("CV-CNN", "plain", "base", 0.0), ("+ rot. aug.", "plain", "base", 1.0),
       ("+ OAC-fix", "oacfix", "base", 0.0), ("Steerable", "raw", "steermag", 0.0),
       ("Discrete", "plain", "eqf", 0.0)]
NEW = [("+ OAC (mean)", "oacmean", "base", 0.0), ("Roll-inv. CNN", "roll", "roll", 0.0),
       ("CV-MsAtViT", "plain", "msat", 0.0)]


def partition(sc, gt, sd):
    """Identical to exp41 part_disjoint."""
    ncl = int(gt.max())
    trm, tem, _ = block_buffer_split(gt, W=15, block=BLOCK[sc], test_frac=0.7, seed=sd)
    te = np.nonzero(tem); rng = np.random.default_rng(sd)
    if len(te[0]) > 120_000:
        k = rng.choice(len(te[0]), 120_000, replace=False); te = (te[0][k], te[1][k])
    tr = E.pick(gt, trm, ncl, E.BUDGET[sc], sd)
    m = np.zeros(gt.shape, bool); m[tr] = True
    return tr, te, int(verify_no_overlap(m, tem, W=15))


def put(sc, nm, sd, rec):
    R.setdefault("%s|%s" % (sc, nm), {})[str(sd)] = rec
    json.dump(R, open(STORE, "w"), indent=1)


def interp(scenes):
    for sc in scenes:
        _, gt, ncl = load_scene(sc); o = []
        for sd in range(N):
            tr, te, ov = partition(sc, gt, sd)
            _, i = cKDTree(np.c_[tr]).query(np.c_[te])
            oa, aa = E.scores(gt[tr][i] - 1, gt[te] - 1, ncl)
            put(sc, "interp", sd, dict(oa=[oa, oa], aa=[aa, aa], overlap=ov,
                ntr=np.bincount(gt[tr], minlength=ncl + 1)[1:].tolist(),
                nte=np.bincount(gt[te], minlength=ncl + 1)[1:].tolist()))
            o.append((oa, aa))
        rs = [R[sc + "|interp"][str(s)] for s in range(N)]
        print("%-9s interp OA %.2f AA %.2f | overlap %d | min train/class %d | min test/class %d"
              % (sc, *np.mean(o, 0), max(r["overlap"] for r in rs),
                 min(min(r["ntr"]) for r in rs), min(min(r["nte"]) for r in rs)), flush=True)


def nets(scenes, arms):
    for nm, pk, kind, aug in arms:
        for sc in scenes:
            done = R.get("%s|%s" % (sc, nm), {})
            todo = [sd for sd in range(N) if str(sd) not in done]
            if not todo:
                continue
            P = PIPE[pk](sc); st = E.stats_for(sc) if pk == "raw" else None
            for sd in todo:
                t0 = time.time(); tr, te, ov = partition(sc, P.gt, sd)
                net = E.train(P, kind, tr[0], tr[1], (P.gt[tr] - 1).astype(np.int64), sd, st, aug=aug)
                s = [E.scores(E.predict(P, net, te[0], te[1], d), P.gt[te] - 1, P.ncl) for d in (0, 45)]
                put(sc, nm, sd, dict(oa=[a for a, _ in s], aa=[b for _, b in s], overlap=ov))
                print("%-9s %-14s %d  OA %.2f / %.2f  AA %.2f  (%.0fs)" % (
                    sc, nm, sd, s[0][0], s[1][0], s[0][1], time.time() - t0), flush=True)
                del net; torch.cuda.empty_cache()
            del P; torch.cuda.empty_cache()


if __name__ == "__main__":
    for part in sys.argv[1:] or ["interp", "gf3", "classic"]:
        if part == "interp": interp(E.GF3 + E.CLASSIC)
        if part == "gf3": nets(E.GF3, OLD + NEW)
        if part == "classic": nets(E.CLASSIC, NEW)
    print("done")
