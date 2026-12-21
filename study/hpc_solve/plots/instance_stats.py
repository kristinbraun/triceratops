"""Descriptive statistics of the benchmark set, per breakpoint count.

Reads common.INSTANCE_STATS (../instance_stats_noscale.csv, one row per run
of the test set) and writes to tables/:

- instance_stats.tex / instance_stats.csv: per breakpoint count B the number
  of runs and, for each quantity, min, lower quartile, median, upper quartile
  and max over the runs at that B:
    rows, columns, nonzeros         of the full LP (constraint matrix)
    k                               nonlinear functions (blocks)
    block columns [%]               lambda columns / all columns
    extreme breakpoints [%]         extreme / lambda columns
    shared argument                 blocks whose argument variable (without
                                    the per-block scaling copy) is also the
                                    argument of another block
  Statistics are never pooled over breakpoint counts.
    density [%]                     nonzeros / (rows * columns)
- instance_stats_chapter.tex: compact version for the results chapter, one
  column per B, median of every quantity and maximum of rows, columns,
  nonzeros and k (no quartiles, no extreme/shared rows).
- instance_stats_k.tex / instance_stats_k.csv: per B the number of runs with
  k in 1, 2-10, 11-100, 101-1000, >1000.

All runs of the test set are counted, also the ones no HiGHS arm can read
(column highs_unreadable of the input).
"""

import os

import numpy as np
import pandas as pd

import common as c

SOURCE = c.INSTANCE_STATS

# (column, label, scale, integer)
QUANTITIES = [
    ("rows", "rows", 1, True),
    ("cols", "columns", 1, True),
    ("nonzeros", "nonzeros", 1, True),
    ("k", "$k$", 1, True),
    ("block_col_share", r"block columns [\%]", 100, False),
    ("extreme_share", r"extreme breakpoints [\%]", 100, False),
    ("orig_shared_blocks", "shared argument", 1, True),
    ("density", r"density [\%]", 100, False),
]
# compact chapter table: (column, label, statistic, format)
CHAPTER_ROWS = [
    ("median", [("rows", "rows"), ("cols", "columns"), ("nonzeros", "non-zeros"),
                ("density", r"density [\%]"), ("k", "nonlinearities $k$"),
                ("block_col_share", r"block columns [\%]")]),
    ("max", [("rows", "rows"), ("cols", "columns"), ("nonzeros", "non-zeros"),
             ("k", "nonlinearities $k$")]),
]
CHAPTER_DIGITS = {"density": 2, "block_col_share": 1}
STATS = [("min", 0.0), ("q1", 0.25), ("median", 0.5), ("q3", 0.75), ("max", 1.0)]
K_BINS = [(1, 1, "1"), (2, 10, "2--10"), (11, 100, "11--100"), (101, 1000, "101--1{,}000"),
          (1001, np.inf, r"${>}\,1{,}000$")]


def fmt_int(x):
    return "{:,}".format(int(round(x))).replace(",", "{,}")


def fmt_b(b):
    return "{:,}".format(b).replace(",", "{,}")


def summary(df):
    rows = []
    for b in c.BREAKPOINTS:
        g = df[df["breakpoints"] == b]
        for col, label, scale, integer in QUANTITIES:
            v = g[col].astype(float) * scale
            row = {"breakpoints": b, "runs": len(g), "quantity": col}
            for name, q in STATS:
                # quartiles by linear interpolation (numpy default)
                row[name] = float(np.quantile(v, q))
            rows.append(row)
    return pd.DataFrame(rows)


def k_distribution(df):
    rows = []
    for b in c.BREAKPOINTS:
        g = df[df["breakpoints"] == b]
        row = {"breakpoints": b, "runs": len(g)}
        for lo, hi, _ in K_BINS:
            key = "k_%d_%s" % (lo, "inf" if hi == np.inf else "%d" % hi)
            row[key] = int(((g["k"] >= lo) & (g["k"] <= hi)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def to_latex(table):
    labels = {col: (label, integer) for col, label, _, integer in QUANTITIES}
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"breakpoints & quantity & min & $Q_1$ & median & $Q_3$ & max \\",
        r"\midrule",
    ]
    for b, group in table.groupby("breakpoints", sort=False):
        first = True
        for _, row in group.iterrows():
            label, integer = labels[row["quantity"]]
            cell = r"\begin{tabular}[c]{@{}l@{}}%s\\(%d runs)\end{tabular}" % (fmt_b(b), row["runs"])
            head = r"\multirow{%d}{*}{%s}" % (len(group), cell) if first else ""
            # quartiles of integer quantities may be fractional; shown rounded
            f = fmt_int if integer else (lambda x: "%.1f" % x)
            lines.append("%s & %s & %s \\\\" % (head, label, " & ".join(f(row[name]) for name, _ in STATS)))
            first = False
        lines.append(r"\midrule" if b != c.BREAKPOINTS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def chapter_to_latex(table):
    """One column per breakpoint count; medians, then maxima."""
    bs = list(c.BREAKPOINTS)
    cell = {(r["breakpoints"], r["quantity"]): r for _, r in table.iterrows()}
    runs = {b: int(cell[(b, "rows")]["runs"]) for b in bs}
    lines = [
        r"\begin{tabular}{l%s}" % ("r" * len(bs)),
        r"\toprule",
        r" & \multicolumn{%d}{c}{breakpoints per nonlinearity} \\" % len(bs),
        r"\cmidrule(lr){2-%d}" % (1 + len(bs)),
        r" & %s \\" % " & ".join(fmt_b(b) for b in bs),
        r"\midrule",
        r"\lps & %s \\" % " & ".join(fmt_int(runs[b]) for b in bs),
    ]
    for stat, rows in CHAPTER_ROWS:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (1 + len(bs), stat))
        for col, label in rows:
            digits = CHAPTER_DIGITS.get(col)
            f = (lambda x, d=digits: "%.*f" % (d, x)) if digits is not None else fmt_int
            lines.append(r"\quad %s & %s \\" % (label, " & ".join(f(cell[(b, col)][stat]) for b in bs)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def k_to_latex(table):
    lines = [
        r"\begin{tabular}{lr%s}" % ("r" * len(K_BINS)),
        r"\toprule",
        r" & & \multicolumn{%d}{c}{runs with $k$ in} \\" % len(K_BINS),
        r"\cmidrule(lr){3-%d}" % (2 + len(K_BINS)),
        r"breakpoints & runs & %s \\" % " & ".join(lab for _, _, lab in K_BINS),
        r"\midrule",
    ]
    keys = [k for k in table.columns if k.startswith("k_")]
    for _, row in table.iterrows():
        lines.append("%s & %d & %s \\\\" % (fmt_b(row["breakpoints"]), row["runs"],
                                            " & ".join("%d" % row[k] for k in keys)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    df = pd.read_csv(SOURCE)
    df["density"] = df["nonzeros"] / (df["rows"].astype(float) * df["cols"].astype(float))
    keys = c.test_keys()
    if len(df) != len(keys):
        print("warning: %d runs in %s, %d in the test set" % (len(df), SOURCE, len(keys)))
    os.makedirs(c.TABLE_DIR, exist_ok=True)

    table = summary(df)
    table.to_csv(os.path.join(c.TABLE_DIR, "instance_stats.csv"), index=False, float_format="%.4f")
    with open(os.path.join(c.TABLE_DIR, "instance_stats.tex"), "w", encoding="utf-8") as f:
        f.write(to_latex(table))
    print("wrote tables/instance_stats.tex and tables/instance_stats.csv")
    with open(os.path.join(c.TABLE_DIR, "instance_stats_chapter.tex"), "w", encoding="utf-8") as f:
        f.write(chapter_to_latex(table))
    print("wrote tables/instance_stats_chapter.tex")

    kd = k_distribution(df)
    kd.to_csv(os.path.join(c.TABLE_DIR, "instance_stats_k.csv"), index=False)
    with open(os.path.join(c.TABLE_DIR, "instance_stats_k.tex"), "w", encoding="utf-8") as f:
        f.write(k_to_latex(kd))
    print("wrote tables/instance_stats_k.tex and tables/instance_stats_k.csv")


if __name__ == "__main__":
    main()
