"""Chain-length statistics per breakpoint count (Table A1 of the paper).

Usage:
  find BP_DIR -name "*_breakpoints_names.txt" | sort | xargs awk -f chains.awk > chains_noscale.txt
  python chains_eval.py chains_noscale.txt instance_stats_noscale.csv > chains_summary_noscale.txt
with BP_DIR the folder of the breakpoint files of the study.

Input: chains_noscale.txt, one line per block:
instance bp n_lower_inner n_upper_inner n_removed.
kappa_lower = n_lower_inner + 1, kappa_upper = n_upper_inner + 1 (edges of the chain).
Only LPs with lp_ok == 1 in instance_stats_noscale.csv count.
"""
import sys
import pandas as pd

chains, stats = sys.argv[1], sys.argv[2]
d = pd.read_csv(chains, sep=" ", header=None, names=["instance", "bp", "nl", "nu", "nr"])
s = pd.read_csv(stats)
ok = s.loc[s["lp_ok"] == 1, ["instance", "breakpoints", "k"]].rename(columns={"breakpoints": "bp"})
d = d.merge(ok[["instance", "bp"]], on=["instance", "bp"])

bad = d[d.nl + d.nu + 2 + d.nr != d.bp]
print("blocks with inconsistent counts:", len(bad))
cnt = d.groupby(["instance", "bp"]).size().rename("blocks").reset_index().merge(ok, on=["instance", "bp"])
print("LPs whose block count != k:", int((cnt.blocks != cnt.k).sum()), "of", len(cnt))

d["kl"], d["ku"] = d.nl + 1, d.nu + 1
d["kmax"] = d[["kl", "ku"]].max(axis=1)
d["N"] = d.bp - 1  # edges of the PWL function
d["cls"] = "mixed"
d.loc[(d.nu == 0) & (d.nl > 0), "cls"] = "convex"
d.loc[(d.nl == 0) & (d.nu > 0), "cls"] = "concave"
d.loc[(d.nl == 0) & (d.nu == 0), "cls"] = "linear"
d["extreme_share"] = (d.nl + d.nu + 2) / d.bp
d["kmax_share"] = d.kmax / d.N

rows = []
for bp, g in d.groupby("bp"):
    r = {"bp": bp, "LPs": g.instance.nunique(), "blocks": len(g)}
    for c in ["convex", "concave", "mixed", "linear"]:
        r[c + " %"] = 100 * (g.cls == c).mean()
    r["kmax = N %"] = 100 * (g.kmax == g.N).mean()
    for q in [0.1, 0.25, 0.5, 0.75]:
        r["kmax/N q%d" % int(100 * q)] = g.kmax_share.quantile(q)
    r["extreme share median"] = g.extreme_share.median()
    r["extreme share mean"] = g.extreme_share.mean()
    # per LP: median over blocks, then median over LPs
    per_lp = g.groupby("instance").kmax_share.median()
    r["LP-median kmax/N, median over LPs"] = per_lp.median()
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index("bp").T.round(3).to_string())
