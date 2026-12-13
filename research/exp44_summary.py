"""Table and paired tests for the disjoint-partition comparison (exp41 + exp44)."""
import json
import numpy as np
from scipy.stats import ttest_rel
R = json.load(open("exp44_results.json"))
R41 = json.load(open("exp41_results.json"))
M = ["interp", "CV-CNN", "+ rot. aug.", "+ OAC (mean)", "+ OAC-fix", "Roll-inv. CNN", "CV-MsAtViT", "Steerable", "Discrete"]
S = ["air_gz", "air_sh", "air_bj", "flevoland", "sanfran", "ober"]
def runs(sc, m):
    k = sc + "|" + m
    if k in R and len(R[k]) == 10:
        return np.array([R[k][str(s)]["oa"] for s in range(10)]), np.array([R[k][str(s)]["aa"] for s in range(10)])
    # airborne results of exp41 (same partitions); the paper's steerable network has no relative-phase readout
    k = "disj|%s|%s" % (sc, {"Steerable": "Steerable (no rel. phase)"}.get(m, "CV-CNN " + m if m[0] == "+" else m))
    if k in R41:
        return np.array(R41[k]["runs"], float)[:, :2], None
    return None, None
if __name__ == "__main__":
    D = {(s, m): runs(s, m) for s in S for m in M}
    for s in S:
        print("\n" + s)
        base = D[s, "Discrete"][0]
        for m in M:
            o, a = D[s, m]
            if o is None: print("  ", m, "MISSING"); continue
            l = "  %-15s n=%d OA %.2f (%.2f) / %.2f (%.2f) drop %.2f" % (m, len(o), o[:,0].mean(), o[:,0].std(ddof=1), o[:,1].mean(), o[:,1].std(ddof=1), o[:,0].mean()-o[:,1].mean())
            if a is not None: l += "  AA %.2f/%.2f" % tuple(a.mean(0))
            for nm in ("Discrete", "Steerable", "CV-CNN", "+ OAC-fix"):
                b = D[s, nm][0]
                if b is not None and m not in (nm,):
                    l += " | vs %s d0 %+.2f p=%.4f" % (nm[:9], (o[:,0]-b[:,0]).mean(), ttest_rel(o[:,0], b[:,0]).pvalue)
            print(l)
