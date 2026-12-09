"""Chain time of TRI per run.

TRI computes the lower and upper chains of its blocks itself, inside the run
clock (Highs::optimizeModel), from the matrix as HiGHS read it; the runtimes
of the arms with a breakpoint file in results_hr_*.csv already include this
time. The solve scripts copied the three "Block hull" lines of Highs.log of
every run into hull_lines_<name>.txt, prefixed with "STEM BP ARM". The tasks
appended to these files without a lock, so a few lines are cut or lost; only
complete lines are parsed and the number of runs without a value is printed.

Writes results_hr_hull.csv (DATA_DIR; one row per instance, breakpoints, arm,
latest line wins) and prints, per breakpoint count, for the TRI arm: number
of runs with a value, median and maximum of the chain time (the order step
and the monotone chain), the share of the order step, and the counts of the
order step (blocks with scattered columns, reversed, merged, maximum number of
increasing runs, equal x) and of the comparison with the chains in the
breakpoint file. Not part of make_all.py; reproduce.py runs it.

Usage: python eval_hull_rerun.py   (hull_lines_*.txt in DATA_DIR)
"""
import os
import re

import pandas as pd

import common as c

FILES = ("hull_lines_tri_lambda.txt", "hull_lines_variants.txt")
OUT = os.path.join(c.DATA_DIR, "results_hr_hull.csv")
PREFIX = r"^(?P<instance>t_\S+) (?P<breakpoints>\d+) (?P<arm>with_\w+) "
PATTERNS = {
    "time": re.compile(PREFIX + r"Block hull time: (?P<hull_sec>[0-9.eE+-]+) \(sort (?P<sort_sec>[0-9.eE+-]+), "
                       r"chains (?P<chain_sec>[0-9.eE+-]+)\), blocks (?P<blocks>\d+), "
                       r"breakpoints (?P<hull_breakpoints>\d+)$"),
    "check": re.compile(PREFIX + r"Block hull check: (?P<blocks_differ>\d+) of \d+ blocks differ from the "
                        r"breakpoint file, chain points (?P<chain_points>\d+) \(file (?P<file_points>\d+)\)$"),
    "order": re.compile(PREFIX + r"Block hull order: (?P<scattered>\d+) blocks with scattered columns, "
                        r"(?P<reversed>\d+) reversed, (?P<merged>\d+) merged \(at most (?P<max_runs>\d+) runs\), "
                        r"(?P<equal_x>\d+) with equal x, (?P<swapped>\d+) swapped against the file; "
                        r"chains (?P<chains>\w+)$"),
}


def parse():
    rows = {}
    bad = 0
    for name in FILES:
        path = os.path.join(c.DATA_DIR, name)
        if not os.path.exists(path):
            print("missing", name)
            continue
        with open(path) as fh:
            for line in fh:
                line = line.rstrip("\n")
                for pattern in PATTERNS.values():
                    m = pattern.match(line)
                    if m:
                        d = m.groupdict()
                        key = (d.pop("instance"), int(d.pop("breakpoints")), d.pop("arm"))
                        rows.setdefault(key, {}).update(d)
                        break
                else:
                    bad += 1
    frame = pd.DataFrame([dict(zip(("instance", "breakpoints", "arm"), k), **v) for k, v in rows.items()])
    for col in frame.columns:
        if col not in ("instance", "arm", "chains"):
            frame[col] = pd.to_numeric(frame[col])
    print("hull lines: %d runs, %d cut or interleaved lines skipped" % (len(frame), bad))
    return frame


def main():
    hull = parse()
    hull.sort_values(["arm", "breakpoints", "instance"]).to_csv(OUT, index=False)
    print("wrote", OUT)
    data = c.load(arms=(c.TRI,), verbose=False).drop(columns=["hull_sec"], errors="ignore")
    tri = data[data["arm"] == c.TRI].merge(hull[hull["arm"] == c.TRI], on=["instance", "breakpoints", "arm"],
                                           how="left")
    # runs TRI reads (a row with a status); the chain time exists for every one of them
    read = tri[tri["status"] != "no status"]
    for b, g in read.groupby("breakpoints"):
        h = g[g["hull_sec"].notna()]
        top = h.loc[h["hull_sec"].idxmax()]
        print("B=%5d: %4d read runs, %4d with chain time; median %.5f s, max %.4f s (%s); order step %.0f%% "
              "of the total; scattered %d, reversed %d, merged blocks in %d runs, at most %d runs, equal x %d; "
              "runs whose file chains differ %d, swapped %d; median runtime %.2f s"
              % (b, len(g), len(h), h["hull_sec"].median(), h["hull_sec"].max(), top["instance"],
                 100 * h["sort_sec"].sum() / h["hull_sec"].sum(), (h["scattered"] > 0).sum(),
                 (h["reversed"] > 0).sum(), (h["merged"] > 0).sum(), h["max_runs"].max(),
                 (h["equal_x"] > 0).sum(), (h["blocks_differ"] > 0).sum(), (h["swapped"] > 0).sum(),
                 g["runtime"].median()))
        share = h["hull_sec"] / h["runtime"].clip(lower=c.TIME_FLOOR)
        print("         chain time / runtime: median %.4f, max %.3f" % (share.median(), share.max()))


if __name__ == "__main__":
    main()
