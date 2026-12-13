"""Exp. 43 - spatially varying rotation field for the steerable network without
the relative-phase readout (the configuration used in the GRSL letter).

Same fields (rng 4242, exp29 / exp41 part_field), same random splits and seeds
(0, 1, 2) and same evaluation pixels as the other rows of the field table.
Results are stored in exp41_results.json as field|<scene>|Steerable (no rel. phase).
"""
import numpy as np, torch, time, sys
sys.path.insert(0, ".")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import exp41_revision as E
from polsar_lib import rot6_torch
from exp29_field import measured_ratio, fit_sigma, make_field, AMPS


class RawFieldPipe(E.RawPipe):
    F = None

    def set_field(s, f):
        s.F = (None if f is None else
               torch.from_numpy(np.pad(f, s.M, mode="edge")).to(s.dev))

    def grab(s, r, c, th=None):
        rr = r[:, None, None] + s.off[None, :, None]
        cc = c[:, None, None] + s.off[None, None, :]
        xr = s.Pr[rr, cc].permute(0, 3, 1, 2).contiguous()
        xi = s.Pi[rr, cc].permute(0, 3, 1, 2).contiguous()
        if s.F is not None:
            xr, xi = rot6_torch(xr, xi, s.F[rr, cc])
        if th is not None:
            xr, xi = rot6_torch(xr, xi, th)
        return xr, xi


for sc in E.CLASSIC:
    key = "field|%s|Steerable (no rel. phase)" % sc
    if key in E.R:
        continue
    t0 = time.time()
    ratio, _ = measured_ratio(sc)
    sigma = fit_sigma(ratio)
    P = RawFieldPipe(sc, norm="equivariant", eval_cap=150_000)
    st = E.stats_for(sc)
    rngf = np.random.default_rng(4242)
    fields = {a: make_field(P.gt.shape, a, sigma, rngf) for a in AMPS if a > 0}
    rows = []
    for sd in (0, 1, 2):
        P.set_field(None)
        tr, te = E.random_split(P, sd)
        net = E.train(P, "steermag", P.lr[tr], P.lc[tr], P.y[tr], sd, st)
        accs = []
        for a in AMPS:
            P.set_field(None if a == 0 else fields[a])
            accs.append(E.scores(E.predict(P, net, P.lr[te], P.lc[te], 0), P.y[te], P.ncl)[0])
        rows.append((accs, 0.0))
        print(sc, sd, ["%.2f" % v for v in accs], "%.0fs" % (time.time() - t0), flush=True)
        del net; torch.cuda.empty_cache()
    E.store(key, rows, dict(amps=AMPS, sigma=sigma))
    del P; torch.cuda.empty_cache()
print("done")
