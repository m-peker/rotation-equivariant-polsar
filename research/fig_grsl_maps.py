"""GRSL Fig. 1: GF-3 Beijing maps at 0 and 45 degrees (from exp42_maps_gf3.py)."""
import numpy as np, json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, ".")
from polsar_data import load_scene

SC = sys.argv[1] if len(sys.argv) > 1 else "air_bj"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../paper_grsl/fig1.pdf"
SPLIT = sys.argv[3] if len(sys.argv) > 3 else "disj"
R = json.load(open("exp42_results.json"))
# dataset palette (AIR-PolSAR-Seg-2.0 documentation), index as in air2.PALETTE
COL = {0: (1, 1, 1), 1: (1, 1, 0), 2: (0, .8, 0), 3: (0, 1, 1), 4: (0, 0, 1),
       5: (1, 0, 0), 6: (1, 0, 1)}
NAME = {1: "Building", 2: "Vegetation", 3: "Road", 4: "Water", 5: "Bare soil",
        6: "Mountain"}

def rgb(m):
    out = np.ones(m.shape + (3,))
    for k, c in COL.items():
        out[m == k] = c
    return out

X, gt, ncl = load_scene(SC)
# Pauli RGB from the diagonal of T: R=T22 (double bounce), G=T33, B=T11
def st(a):
    a = 10 * np.log10(np.clip(a, 1e-10, None)); lo, hi = np.percentile(a, (1, 99.5))
    return np.clip((a - lo) / (hi - lo), 0, 1)
pauli = np.stack([st(X[..., 1].real), st(X[..., 2].real), st(X[..., 0].real)], -1)
del X
ld = lambda n, d: np.load("figs/gf3map_%s_%s_%s_%g.npy" % (SC, SPLIT, n, d))
cn0, cn45, eq0, eq45 = ld("cvcnn", 0), ld("cvcnn", 45), ld("discrete", 0), ld("discrete", 45)
lab = gt > 0
chg_cn = 100 * (cn0[lab] != cn45[lab]).mean()
n_eq = int((eq0[lab] != eq45[lab]).sum()); chg_eq = 100 * n_eq / lab.sum()
print("changed labels: CV-CNN %.1f %%, discrete %d of %d" % (chg_cn, n_eq, lab.sum()))
oa = lambda n, d: R["%s|%s|%s|%g" % (SPLIT, SC, n, d)]["oa_test"]

plt.rcParams.update({"font.family": "serif", "font.size": 7.5,
                     "mathtext.fontset": "stix"})
fig, ax = plt.subplots(1, 5, figsize=(7.16, 1.72))
panels = [(pauli, "(a) Pauli RGB\nGaofen-3, Beijing"), (rgb(gt), "(b) Reference\n "),
          (rgb(cn0), "(c) CV-CNN, $\\theta=0^\\circ$\nOA %.1f%%" % oa("cvcnn", 0)),
          (rgb(cn45), "(d) CV-CNN, $\\theta=45^\\circ$\nOA %.1f%%, %.1f%% relabeled" % (oa("cvcnn", 45), chg_cn)),
          (rgb(eq45), "(e) Ours, $\\theta=45^\\circ$\nOA %.1f%%, %s relabeled" % (oa("discrete", 45), "1 pixel" if n_eq == 1 else "%d pixels" % n_eq))]
for a, (im, t) in zip(ax, panels):
    a.imshow(im, interpolation="nearest"); a.set_title(t, pad=2, fontsize=7)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_linewidth(0.4)
fig.legend(handles=[Patch(facecolor=COL[k], edgecolor="k", lw=0.3, label=NAME[k])
                    for k in range(1, ncl + 1)],
           loc="lower center", ncol=ncl, frameon=False, fontsize=7,
           handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0.5, -0.04))
fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.10, wspace=0.04)
fig.savefig(OUT, dpi=300)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=200)
print("saved", OUT)
