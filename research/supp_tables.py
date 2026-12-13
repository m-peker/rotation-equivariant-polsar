"""Tables of the supplementary file, written as LaTeX from the stored results
(exp29, exp34, exp41, exp44, exp45, interp_random). No training.
Usage: python supp_tables.py OUTPUT.tex
"""
import json, sys
import numpy as np
from scipy.stats import ttest_rel
from exp44_summary import runs, R as R44, R41
from exp44_disjoint_all import partition, BLOCK
from exp41_revision import BUDGET
from polsar_data import load_scene

S = ["air_gz", "air_sh", "air_bj", "flevoland", "sanfran", "ober"]
NM = dict(zip(S, ["Guangzhou", "Shanghai", "Beijing", "Flevoland", "San Francisco", "Oberpf."]))
M = [("interp", "Interpolation"), ("CV-CNN", "CV-CNN"), ("CV-MsAtViT", "CV-MsAtViT"), ("+ rot. aug.", r"+ rot.\ aug."),
     ("+ OAC (mean)", "+ OAC (mean)"), ("+ OAC-fix", "+ OAC-fix"), ("Roll-inv. CNN", r"Roll-inv.\ CNN"),
     ("Discrete", "Discrete (ours)"), ("Steerable", "Steerable (ours)")]
R45 = json.load(open("exp45_results.json"))
out = []
row = lambda c: out.append(" & ".join(c) + r"\\")


def rng(f, a, b):
    return f % a if a == b else (f + "--" + f) % (a, b)


def env(name, body):
    out.append("\\newcommand{\\%s}{%%" % name); body(); out.append("}")


def holm(p):
    o = np.argsort(p); r = np.empty(len(p)); c = 0
    for i, j in enumerate(o): c = max(c, min(1, (len(p) - i) * p[j])); r[j] = c
    return r


def aa0(sc, m):
    _, a = runs(sc, m)
    if a is not None: return a[:, 0].mean()
    k = "disj|%s|%s" % (sc, {"Steerable": "Steerable (no rel. phase)"}.get(m, "CV-CNN " + m if m[0] == "+" else m))
    return R41[k]["aa"]


def t_std():
    for m, nm in M:
        o = {s: runs(s, m)[0].std(0, ddof=1) for s in S}
        row([nm] + ["%.2f & %.2f" % tuple(o[s]) for s in S] + ["%.2f" % aa0(s, m) for s in S[3:]])


def diff(a, b, deg):
    d = [(runs(s, a)[0][:, deg], runs(s, b)[0][:, deg]) for s in S]
    p = holm([ttest_rel(x, y).pvalue for x, y in d]); c = []
    for (x, y), q in zip(d, p):
        s = "$%+.2f$ (%s)" % ((x - y).mean(), "$<$.001" if q < .001 else ("%.3f" % q).lstrip("0") if q < .9995 else "1")
        c.append(r"\textbf{%s}" % s.replace("$%+.2f$" % (x - y).mean(), r"\boldmath$%+.2f$" % (x - y).mean()) if q < .05 else s)
    return c


def t_pair():
    for a in ("Discrete", "Steerable"):
        for deg in (0, 1):
            out.append(r"\multicolumn{7}{l}{\textit{%s network, $\theta=%d^\circ$}}\\" % (a, 45 * deg))
            for b, nm in M:
                if b in ("interp", a) or (a == "Steerable" and b == "Discrete"): continue
                if deg and b in ("+ OAC-fix", "Roll-inv. CNN", "Steerable"): continue     # both invariant: as at 0
                row(["vs.\\ " + nm.replace(" (ours)", "")] + diff(a, b, deg))
        if a == "Discrete": out.append(r"\midrule")


def t_field():
    for m, nm in M:
        k = "flevoland|" + m
        if k not in R45: continue
        c = [nm]
        for s in S[3:]:
            v = np.array([R45["%s|%s" % (s, m)][str(i)] for i in range(10)])
            c += ["%.2f" % v[:, 0].mean()] + [("%.2f" % (abs(x) if abs(x) < .005 else x)).replace("-", "$-$") for x in (v[:, :1] - v[:, 1:5]).mean(0)]
        row(c)


def t_part():
    e29, e34, ir = (json.load(open(f)) for f in ("exp29_results.json", "exp34_results.json", "interp_random_results.json"))
    for s in S:
        _, gt, ncl = load_scene(s); tr, te, ov = [], [], []
        for sd in range(10):
            a, b, o = partition(s, gt, sd); ov.append(o)
            tr.append(np.bincount(gt[a], minlength=ncl + 1)[1:]); te.append(len(b[0]))
        tr = np.array(tr); k = s + "|baseline"
        cv = (e29 if k in e29 else e34)[k]["mean"][0]
        print(s, gt.shape, ncl, "labeled", (gt > 0).sum(), "train", tr.sum(1), "min/class", tr.min(), "short", (tr < BUDGET[s]).sum(), np.sort(tr[tr < BUDGET[s]])[:12], "test", min(te), max(te), "overlap", max(ov), "cv", cv)
        row([NM[s], r"$%d\times%d$" % gt.shape, str(ncl), "{:,}".format((gt > 0).sum()).replace(",", r"\,"), str(BLOCK[s]), str(BUDGET[s]),
             rng("%d", tr.sum(1).min(), tr.sum(1).max()), str(tr.min()), rng("%.0f", min(te) / 1e3, max(te) / 1e3), "%.2f" % cv, "%.2f" % ir[s]["oa"]])


if __name__ == "__main__":
    for n, f in (("tabStd", t_std), ("tabPair", t_pair), ("tabField", t_field), ("tabPart", t_part)): env(n, f)
    open(sys.argv[1], "w", newline="\n").write("\n".join(out) + "\n")
