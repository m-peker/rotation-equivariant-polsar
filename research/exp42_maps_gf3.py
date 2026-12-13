"""Exp. 42 - full-scene classification maps of a GF-3 scene under rotation (GRSL figure).

Trains the CV-CNN and the discrete equivariant network on one AIR-PolSAR-Seg-2.0
scene and predicts every labeled pixel at theta = 0 and 45 degrees. The split is
partition 0 of exp44 (block and buffer, no train-test patch overlap; default) or
the random split of exp41 (seed 0). OA(test) is computed on the test pixels.
Maps go to figs/gf3map_<scene>_<split>_<model>_<theta>.npy, scores to
exp42_results.json under "<split>|<scene>|<model>|<theta>".
Usage: python exp42_maps_gf3.py [air_bj|air_sh|air_gz] [disj|random]
"""
import numpy as np, torch, json, os, sys, time
sys.path.insert(0, ".")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from pipe_ms import MSPipe
from exp41_revision import train, predict, scores, random_split

SC = sys.argv[1] if len(sys.argv) > 1 else "air_bj"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "disj"
SEED = 0
STORE = "exp42_results.json"
R = json.load(open(STORE)) if os.path.exists(STORE) else {}
os.makedirs("figs", exist_ok=True)

P = MSPipe(SC, norm="equivariant", eval_cap=150_000)
if SPLIT == "random":
    tr, te = random_split(P, SEED)
else:
    from exp44_disjoint_all import partition
    ix = np.full(P.gt.shape, -1, np.int64); ix[P.lr, P.lc] = np.arange(len(P.lr))
    a, b, ov = partition(SC, P.gt, SEED); tr, te = ix[a], ix[b]
    assert ov == 0 and tr.min() >= 0 and te.min() >= 0
print(SC, "labeled", len(P.y), "train", len(tr), flush=True)
for name, kind in (("cvcnn", "base"), ("discrete", "eqf")):
    t0 = time.time()
    net = train(P, kind, P.lr[tr], P.lc[tr], P.y[tr], SEED, None)
    for deg in (0, 45):
        pr = predict(P, net, P.lr, P.lc, deg)
        m = np.zeros(P.gt.shape, np.uint8); m[P.lr, P.lc] = pr + 1
        np.save("figs/gf3map_%s_%s_%s_%g.npy" % (SC, SPLIT, name, deg), m)
        oa_all, aa_all = scores(pr, P.y, P.ncl)
        oa_te, aa_te = scores(pr[te], P.y[te], P.ncl)
        R["%s|%s|%s|%g" % (SPLIT, SC, name, deg)] = dict(oa_all=oa_all, aa_all=aa_all,
                                                oa_test=oa_te, aa_test=aa_te)
        json.dump(R, open(STORE, "w"), indent=1)
        print("%-9s %4g deg  OA(test)=%6.2f  OA(all)=%6.2f  (%.0fs)"
              % (name, deg, oa_te, oa_all, time.time() - t0), flush=True)
    del net; torch.cuda.empty_cache()
np.save("figs/gf3map_%s_gt.npy" % SC, P.gt.astype(np.uint8))
print("done")
