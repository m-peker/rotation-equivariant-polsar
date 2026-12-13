"""Exp. 45 - spatially varying rotation and the normalization ablation on the
spatially disjoint partitions (airborne scenes).

exp29 / exp41 / exp43 measured the loss under a rotation field on random splits.
This repeats the comparison on the ten block-and-buffer partitions of exp44,
with the same fields (exp29: rng 4242, correlation length fitted per scene).
Every network is also evaluated under global rotations of 10 and 45 degrees.
"ablation": discrete network behind per-channel standardization, Flevoland.

Resumable per seed into exp45_results.json; "runs" order: field standard
deviation 0, 5, 10, 20 degrees, then global rotation 10, 45 degrees.
Usage: python exp45_field_disjoint.py [field] [ablation]
"""
import numpy as np, torch, json, os, sys, time
sys.path.insert(0, ".")
import exp41_revision as E
from exp44_disjoint_all import partition
from exp29_field import FieldPipe, FieldOAC, measured_ratio, fit_sigma, make_field, AMPS
from pipe_ms import MSPipe

STORE = "exp45_results.json"
R = json.load(open(STORE)) if os.path.exists(STORE) else {}
N = 10
kw = dict(norm="equivariant", eval_cap=150_000)


class RawField(FieldPipe):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); s.raw = True


ARMS = [("CV-CNN", lambda sc: FieldPipe(sc, **kw), "base", 0.0),
        ("+ rot. aug.", lambda sc: FieldPipe(sc, **kw), "base", 1.0),
        ("+ OAC (mean)", lambda sc: FieldOAC(sc, oac="smooth", **kw), "base", 0.0),
        ("+ OAC-fix", lambda sc: E.OACFixPipe(sc, **kw), "base", 0.0),
        ("Discrete", lambda sc: FieldPipe(sc, **kw), "eqf", 0.0),
        ("Steerable", lambda sc: RawField(sc, **kw), "steermag", 0.0)]


def run(sc, nm, mk, kind, aug, fields):
    key = "%s|%s" % (sc, nm)
    todo = [s for s in range(N) if str(s) not in R.get(key, {})]
    if not todo:
        return
    P = mk(sc); st = E.stats_for(sc) if kind == "steermag" else None
    for sd in todo:
        t0 = time.time(); tr, te, ov = partition(sc, P.gt, sd); assert ov == 0
        y = P.gt[te] - 1
        if fields: P.set_field(None)
        net = E.train(P, kind, tr[0], tr[1], (P.gt[tr] - 1).astype(np.int64), sd, st, aug=aug)
        o = []
        for a in (AMPS if fields else AMPS[:1]):
            if fields: P.set_field(None if a == 0 else fields[a])
            o.append(E.scores(E.predict(P, net, te[0], te[1], 0), y, P.ncl)[0])
        if fields: P.set_field(None)
        o += [E.scores(E.predict(P, net, te[0], te[1], d), y, P.ncl)[0] for d in (10, 45)]
        R.setdefault(key, {})[str(sd)] = o
        json.dump(R, open(STORE, "w"), indent=1)
        print("%-9s %-14s %d " % (sc, nm, sd), " ".join("%.2f" % v for v in o),
              " (%.0fs)" % (time.time() - t0), flush=True)
        del net; torch.cuda.empty_cache()
    del P; torch.cuda.empty_cache()


if __name__ == "__main__":
    what = sys.argv[1:] or ["field", "ablation"]
    if "field" in what:
        F = {}
        for sc in E.CLASSIC:
            sg = fit_sigma(measured_ratio(sc)[0]); rng = np.random.default_rng(4242)
            shape = E.load_scene(sc)[1].shape
            F[sc] = {a: make_field(shape, a, sg, rng) for a in AMPS if a > 0}
            print(sc, "sigma", sg, flush=True)
        for arm in ARMS:
            for sc in E.CLASSIC:
                run(sc, *arm, F[sc])
    if "ablation" in what:
        run("flevoland", "Discrete, per-channel std.", lambda sc: MSPipe(sc, norm="channel7", eval_cap=150_000), "eqf", 0.0, None)
    print("done")
