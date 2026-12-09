"""List of the test instances for the appendix of the paper.

Input: common.INSTANCE_STATS (../instance_stats_noscale.csv, one row per LP
of the test set). Output: tables/instance_list.tex, one entry per
instance in three columns (package multicol): the MINLPLib name (without
the prefix t_ of our files), the number k of nonlinearities and a marker for
the breakpoint counts at which no LP was generated (k * kappa > 2.6e6):
a dagger if there is no LP at 10,000 breakpoints, a double dagger if there
is none at 1,000 and 10,000 either.
"""

import os

import pandas as pd

import common as c

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    stats = pd.read_csv(c.INSTANCE_STATS)
    per_instance = stats.groupby("instance").agg(k=("k", "max"), largest=("breakpoints", "max")).reset_index()
    marker = {10000: "", 1000: r"$^\dagger$", 100: r"$^\ddagger$", 10: r"$^\ddagger$"}
    # 5 pt type (\tiny of svjour3) on 5.9 pt instead of 6 pt lines: with 6 pt, the balanced
    # columns on the last page of main_mpc.pdf overran the page by 3.6 pt (9 December 2026)
    lines = [r"\begin{multicols}{3}", r"\fontsize{5}{5.9}\selectfont", r"\noindent"]
    for row in per_instance.sort_values("instance").itertuples():
        name = row.instance[2:] if row.instance.startswith("t_") else row.instance
        name = name.replace("_", r"\_")
        lines.append(r"\texttt{%s}%s\hfill %d\\" % (name, marker[row.largest], row.k))
    lines.append(r"\end{multicols}")
    out = os.path.join(c.TABLE_DIR, "instance_list.tex")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    counts = per_instance["largest"].value_counts().to_dict()
    print("wrote tables/instance_list.tex: %d instances, largest breakpoint count %s" % (len(per_instance), counts))


if __name__ == "__main__":
    main()
