"""Exp. 41 - additional baselines, variants, and the spatially disjoint comparison.

Five parts, each resumable into exp41_results.json and selectable on the
command line (python exp41_revision.py oacfix field steermag augalt disjoint).

oacfix    OAC with the pi/2 ambiguity resolved. After the weight-4 component
          z_c is rotated to phase zero, the only remaining freedom is a
          rotation by pi/2, U(pi/2) = diag(1,-1,-1), which negates the whole
          weight-2 sector. Fixing the sign of the largest patch-mean weight-2
          coordinate removes it, so the canonical form becomes invariant to
          every global rotation. This is the strongest canonicalisation
          baseline we can build from the decomposition.
field     the same OAC under the spatially varying rotation field of Exp. 29
          (same fields, same seeds), to see whether disambiguation also
          rescues it there.
steermag  the steerable network with the readout the ablation found better
          (no relative-phase term), on all six scenes, same protocol as the
          main table. Reported as a variant, since the choice was made after
          seeing Flevoland results.
augalt    alternatives to plain rotation augmentation: augmentation applied
          to half of the samples, and test-time averaging over the eight
          orientations of the N=8 grid, for the plain and the augmented model.
disjoint  the method comparison on the spatially disjoint block-and-buffer
          partition, ten seeds per scene.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import json, os, sys, time
sys.path.insert(0, ".")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from pipe_ms import MSPipe
from polsar_lib import rot6_torch
from equivariant import EqCVCNN_F
from steerable import SteerNet, field_stats
from polsar_data import load_scene
from exp27_oac import CVCNNb
from exp37_steer_ablation import Net as SteerVariant
from disjoint import block_buffer_split, verify_no_overlap

THETAS = [0, 10, 22.5, 45]
BUDGET = {"flevoland": 133, "sanfran": 400, "ober": 666,
          "air_gz": 400, "air_sh": 400, "air_bj": 400}
BLOCK = {"flevoland": 96, "sanfran": 128, "ober": 160}
CLASSIC = ("flevoland", "sanfran", "ober")
GF3 = ("air_gz", "air_sh", "air_bj")
STORE = "exp41_results.json"
R = json.load(open(STORE)) if os.path.exists(STORE) else {}


def seeds(sc):
    return tuple(range(10)) if sc == "flevoland" else (0, 1, 2)


def save():
    json.dump(R, open(STORE, "w"), indent=1)


# --------------------------------------------------------------- pipelines
def canonicalise(s, xr, xi):
    """Patch-mean OAC followed by the weight-2 sign fix. xr, xi: (B,6,H,W)."""
    zr = ((xr[:, 1] - xr[:, 2]) / 2).mean((1, 2))
    zi = xr[:, 5].mean((1, 2))
    xr, xi = rot6_torch(xr, xi, torch.atan2(zi, zr) / 4.0)
    # weight-2 coordinates: Re T12, Re T13 (real part) and Im T12, Im T13
    w2 = torch.stack([xr[:, 3].mean((1, 2)), xr[:, 4].mean((1, 2)),
                      xi[:, 3].mean((1, 2)), xi[:, 4].mean((1, 2))], 1)
    k = w2.abs().argmax(1)
    neg = w2.gather(1, k[:, None]).squeeze(1) < 0
    if neg.any():
        xr, xi = rot6_torch(xr, xi, neg.float() * (np.pi / 2))
    return xr, xi


class OACFixPipe(MSPipe):
    def __init__(s, *a, **k):
        super().__init__(*a, **k)
        s.F = None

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
        xr, xi = canonicalise(s, xr, xi)
        return s.eqn(xr, xi)


class RawPipe(MSPipe):
    def grab(s, r, c, th=None):
        rr = r[:, None, None] + s.off[None, :, None]
        cc = c[:, None, None] + s.off[None, None, :]
        xr = s.Pr[rr, cc].permute(0, 3, 1, 2).contiguous()
        xi = s.Pi[rr, cc].permute(0, 3, 1, 2).contiguous()
        if th is not None:
            xr, xi = rot6_torch(xr, xi, th)
        return xr, xi


def build(kind, ncl, stats):
    return {"base": lambda: CVCNNb(ncl, cin=7),
            "eqf": lambda: EqCVCNN_F(ncl, cin=7, N=8),
            "steer": lambda: SteerNet(ncl, stats=stats),
            "steermag": lambda: SteerVariant(ncl, stats=stats, rout="mag")}[kind]()


# --------------------------------------------------------------- train / eval
def train(pipe, kind, rows, cols, ys, seed, stats, aug=0.0, epochs=120):
    Rt = torch.from_numpy(rows).cuda(); Ct = torch.from_numpy(cols).cuda()
    Yt = torch.from_numpy(ys).cuda()
    torch.manual_seed(seed)
    net = build(kind, pipe.ncl, stats).cuda()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss(); net.train()
    for ep in range(epochs):
        pm = torch.randperm(len(rows), device="cuda")
        for s in range(0, len(rows), 128):
            b = pm[s:s + 128]
            th = None
            if aug > 0:
                th = torch.rand(len(b), device="cuda") * np.pi
                if aug < 1:
                    th = th * (torch.rand(len(b), device="cuda") < aug).float()
            xr, xi = pipe.grab(Rt[b], Ct[b], th)
            opt.zero_grad(); lf(net(xr, xi), Yt[b]).backward(); opt.step()
        sch.step()
    net.eval()
    return net


def predict(pipe, net, rows, cols, deg, tta=False):
    Re = torch.from_numpy(rows).cuda(); Ce = torch.from_numpy(cols).cuda()
    pr = np.empty(len(rows), np.int64)
    with torch.no_grad():
        for s in range(0, len(rows), 1024):
            n = len(Re[s:s + 1024])
            if not tta:
                th = torch.full((n,), np.deg2rad(deg), device="cuda") if deg else None
                out = net(*pipe.grab(Re[s:s + 1024], Ce[s:s + 1024], th))
            else:
                out = 0
                for m in range(8):
                    th = torch.full((n,), np.deg2rad(deg) + m * np.pi / 8, device="cuda")
                    out = out + F.softmax(net(*pipe.grab(Re[s:s + 1024], Ce[s:s + 1024], th)), 1)
            pr[s:s + 1024] = out.argmax(1).cpu().numpy()
    return pr


def scores(pr, y, ncl):
    ok = pr == y
    aa = float(100 * np.mean([ok[y == k].mean() for k in range(ncl) if (y == k).sum()]))
    return float(100 * ok.mean()), aa


def random_split(P, seed):
    rng = np.random.default_rng(1000 + seed)
    tr = np.concatenate([rng.choice(np.nonzero(P.y == k)[0],
                                    min(BUDGET[P.scene], int((P.y == k).sum())),
                                    replace=False) for k in range(P.ncl)])
    return tr, P.cap_eval(np.setdiff1d(np.arange(len(P.y)), tr))


def stats_for(sc):
    Xs, _, _ = load_scene(sc)
    st = field_stats(Xs)
    del Xs
    return st


def store(key, rows, extra=None):
    A = np.array([r[0] for r in rows]); AA = np.array([r[1] for r in rows])
    R[key] = dict(mean=A.mean(0).tolist(), std=A.std(0).tolist(),
                  aa=float(AA.mean()), n=len(rows), runs=A.tolist(), **(extra or {}))
    save()
    print("  %-34s %s  AA=%6.2f  (n=%d)" % (key, "".join("%8.2f" % v for v in A.mean(0)),
                                            AA.mean(), len(rows)), flush=True)


# --------------------------------------------------------------- parts
def random_arms(scenes, arms):
    """arms: list of (name, pipe kind, model kind, aug, tta)."""
    for sc in scenes:
        todo = [a for a in arms if "%s|%s" % (sc, a[0]) not in R]
        if not todo:
            continue
        pipes = {"plain": lambda: MSPipe(sc, norm="equivariant", eval_cap=150_000),
                 "oacfix": lambda: OACFixPipe(sc, norm="equivariant", eval_cap=150_000),
                 "raw": lambda: RawPipe(sc, norm="equivariant", eval_cap=150_000)}
        st = stats_for(sc) if any(a[1] == "raw" for a in todo) else None
        print("\n### %s ###" % sc, flush=True)
        for nm, pk, kind, aug, tta in todo:
            P = pipes[pk]()
            t0 = time.time(); rows = []
            for sd in seeds(sc):
                tr, te = random_split(P, sd)
                net = train(P, kind, P.lr[tr], P.lc[tr], P.y[tr], sd, st, aug=aug)
                accs, aa0 = [], None
                for deg in THETAS:
                    oa, aa = scores(predict(P, net, P.lr[te], P.lc[te], deg, tta), P.y[te], P.ncl)
                    accs.append(oa); aa0 = aa if deg == 0 else aa0
                rows.append((accs, aa0))
                del net; torch.cuda.empty_cache()
            p = sum(q.numel() for q in build(kind, P.ncl, st).parameters())
            store("%s|%s" % (sc, nm), rows, dict(params=p, sec=round(time.time() - t0)))
            del P; torch.cuda.empty_cache()


def part_field():
    from exp29_field import measured_ratio, fit_sigma, make_field, AMPS
    for sc in CLASSIC:
        key = "field|%s|OAC-fix" % sc
        if key in R:
            continue
        ratio, _ = measured_ratio(sc)
        sigma = fit_sigma(ratio)
        P = OACFixPipe(sc, norm="equivariant", eval_cap=150_000)
        rngf = np.random.default_rng(4242)
        fields = {a: make_field(P.gt.shape, a, sigma, rngf) for a in AMPS if a > 0}
        rows = []
        for sd in (0, 1, 2):
            P.set_field(None)
            tr, te = random_split(P, sd)
            net = train(P, "base", P.lr[tr], P.lc[tr], P.y[tr], sd, None)
            accs = []
            for a in AMPS:
                P.set_field(None if a == 0 else fields[a])
                accs.append(scores(predict(P, net, P.lr[te], P.lc[te], 0), P.y[te], P.ncl)[0])
            rows.append((accs, 0.0))
            del net; torch.cuda.empty_cache()
        store(key, rows, dict(amps=AMPS, sigma=sigma))
        del P; torch.cuda.empty_cache()


def pick(gt, mask, ncl, n, seed):
    rng = np.random.default_rng(seed); rs, cs = [], []
    for k in range(1, ncl + 1):
        r, c = np.nonzero((gt == k) & mask)
        if len(r) == 0:
            continue
        p = rng.choice(len(r), min(n, len(r)), replace=False)
        rs.append(r[p]); cs.append(c[p])
    return np.concatenate(rs), np.concatenate(cs)


DISJ_ARMS = [("CV-CNN", "plain", "base", 0.0),
             ("CV-CNN + rot. aug.", "plain", "base", 1.0),
             ("CV-CNN + OAC-fix", "oacfix", "base", 0.0),
             ("Discrete", "plain", "eqf", 0.0),
             ("Steerable", "raw", "steer", 0.0),
             ("Steerable (no rel. phase)", "raw", "steermag", 0.0)]


def part_disjoint():
    for sc in CLASSIC:
        todo = [a for a in DISJ_ARMS if "disj|%s|%s" % (sc, a[0]) not in R]
        if not todo:
            continue
        print("\n### disjoint %s ###" % sc, flush=True)
        st = stats_for(sc)
        for nm, pk, kind, aug in todo:
            P = {"plain": MSPipe, "oacfix": OACFixPipe, "raw": RawPipe}[pk](
                sc, norm="equivariant", eval_cap=150_000)
            t0 = time.time(); rows = []; ovl = 0
            for sd in range(10):
                trm, tem, _ = block_buffer_split(P.gt, W=15, block=BLOCK[sc],
                                                 test_frac=0.7, seed=sd)
                te = np.nonzero(tem)
                rng = np.random.default_rng(sd)
                if len(te[0]) > 120_000:
                    k = rng.choice(len(te[0]), 120_000, replace=False)
                    te = (te[0][k], te[1][k])
                tr = pick(P.gt, trm, P.ncl, BUDGET[sc], sd)
                m = np.zeros(P.gt.shape, bool); m[tr] = True
                ovl = max(ovl, verify_no_overlap(m, tem, W=15))
                ytr = (P.gt[tr] - 1).astype(np.int64)
                net = train(P, kind, tr[0], tr[1], ytr, sd, st, aug=aug)
                yte = P.gt[te] - 1
                accs, aa0 = [], None
                for deg in (0, 45):
                    oa, aa = scores(predict(P, net, te[0], te[1], deg), yte, P.ncl)
                    accs.append(oa); aa0 = aa if deg == 0 else aa0
                rows.append((accs, aa0))
                del net; torch.cuda.empty_cache()
            store("disj|%s|%s" % (sc, nm), rows, dict(overlap=int(ovl), thetas=[0, 45],
                                                      sec=round(time.time() - t0)))
            del P; torch.cuda.empty_cache()


PARTS = {
    "oacfix": lambda: random_arms(CLASSIC + GF3, [("CV-CNN + OAC-fix", "oacfix", "base", 0.0, False)]),
    "field": part_field,
    "steermag": lambda: random_arms(CLASSIC + GF3, [("Steerable (no rel. phase)", "raw", "steermag", 0.0, False)]),
    "augalt": lambda: random_arms(CLASSIC, [("CV-CNN + aug. p=0.5", "plain", "base", 0.5, False),
                                            ("CV-CNN + TTA-8", "plain", "base", 0.0, True),
                                            ("CV-CNN + rot. aug. + TTA-8", "plain", "base", 1.0, True)]),
    "disjoint": part_disjoint,
}

if __name__ == "__main__":
    for part in (sys.argv[1:] or list(PARTS)):
        print("\n================ %s ================" % part, flush=True)
        PARTS[part]()
    print("\nstored in " + STORE)
