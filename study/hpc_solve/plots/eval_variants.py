"""Evaluation of the variant arms (Table A3 of the paper): perturbation from
the start (TRIP), lambda-MIP without perturbation and with the perturbation
policy of TRI, stall thresholds.

Writes the file of the stall arms in common.ARMS (results_hr_variants_full.csv
on PLOTS_DATA=noscale): the arms with_noperturb_stall5000 and
with_noperturb_stall50000 were run only where the threshold can change the
path (5000: main TRI run with >= 5000 phase-2 iterations or not Optimal;
50000: the runs on which the switch fired at 20000); on all other runs they
follow the path of TRI, whose row from the main runs is copied.

Writes tables/variants_chapter.csv and prints per breakpoint count and arm:
solved runs, shifted geometric mean (shift 1 s, unsolved at the time
limit), the ratio of the shifted geometric means arm / TRI and lambda arm /
TRI on the runs at least one of the two solves (as the headline numbers of
the chapter),
the same on the runs of at least 1 s of the pair, and the overlap of the
unsolved readable runs with those of TRI.
"""

import os

import numpy as np
import pandas as pd

import common as c

STALL_ARMS = ("with_noperturb_stall5000", "with_noperturb_stall50000")
LAMBDA_ARMS = (c.LAM, "without_noperturb", "without_noperturb_stall")


def write_full():
    main = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[c.TRI][0]), dtype={"model_status": str})
    var = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[c.TRIP][0]), dtype={"model_status": str})
    tri = main[main["arm"] == c.TRI]
    parts = []
    for arm in STALL_ARMS:
        run = var[var["arm"] == arm]
        done = set(zip(run["instance"], run["breakpoints"]))
        fill = tri[[k not in done for k in zip(tri["instance"], tri["breakpoints"])]].copy()
        fill["arm"] = arm
        parts += [run, fill]
        print("%s: %d runs rerun, %d copied from TRI, switch fired on %d"
              % (arm, len(run), len(fill), int((run["stall_switches"] > 0).sum())))
    pd.concat(parts).to_csv(os.path.join(c.DATA_DIR, c.ARMS[STALL_ARMS[0]][0]), index=False)


def ratio(time_par, solved, a, b, m, hard_only=False):
    """Ratio of the shifted geometric means a / b (shift c.TIME_SHIFT) on all
    runs of the breakpoint count, unsolved runs at the time limit, as in
    summary_chapter."""
    one = pd.Series(True, index=solved.loc[m].index)
    if hard_only:
        one &= time_par.loc[m, [a, b]].max(axis=1) >= c.MIN_SLOW_TIME
    r = c.sgm(time_par.loc[m, a][one], c.TIME_SHIFT) / c.sgm(time_par.loc[m, b][one], c.TIME_SHIFT)
    return float(r), int(one.sum())


def main():
    write_full()
    arms = (c.TRI, c.TRIP) + STALL_ARMS + LAMBDA_ARMS
    data = c.load(arms=arms)
    readable = c.highs_runs(data)
    time_par = c.wide(data, "time_par")
    solved = c.wide(data, "cls") == c.SOLVED
    unsolved_readable = c.wide(readable, "cls") != c.SOLVED
    level = time_par.index.get_level_values("breakpoints")
    level_r = unsolved_readable.index.get_level_values("breakpoints")
    rows = []
    for b in c.BREAKPOINTS:
        m = level == b
        mr = level_r == b
        for arm in arms:
            part = data[(data["arm"] == arm) & (data["breakpoints"] == b)]
            row = {"breakpoints": b, "arm": c.label_short(arm), "solved": int(solved.loc[m, arm].sum()),
                   "sgm": c.sgm(part["time_par"], c.TIME_SHIFT)}
            if arm != c.TRI:
                row["ratio_to_tri"], row["runs_ratio"] = ratio(time_par, solved, arm, c.TRI, m)
                row["ratio_to_tri_hard"], _ = ratio(time_par, solved, arm, c.TRI, m, True)
            # unsolved readable runs of TRI that this arm does not solve either
            tri_un = unsolved_readable.loc[mr, c.TRI]
            row["tri_unsolved"] = int(tri_un.sum())
            row["also_unsolved"] = int((tri_un & unsolved_readable.loc[mr, arm]).sum())
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(c.TABLE_DIR, c.out_name("variants_chapter") + ".csv"), index=False,
                 float_format="%.3f")
    pd.set_option("display.width", 200)
    print(table.round(2).to_string(index=False))
    # lambda with the policy of TRI against lambda as in the main runs
    # iterations: geometric mean ratio on the runs both arms solve
    iters = c.wide(data, "iterations")
    for arm, ref in (("without_noperturb_stall", c.LAM), ("without_noperturb", c.LAM), (c.TRIP, c.TRI),
                     ("with_noperturb_stall5000", c.TRI), ("with_noperturb_stall50000", c.TRI)):
        out = {}
        for b in c.BREAKPOINTS:
            m = (level == b) & solved[arm] & solved[ref] & (iters[arm] > 0) & (iters[ref] > 0)
            out[b] = round(float(np.exp(np.log(iters.loc[m, arm] / iters.loc[m, ref]).mean())), 3)
        print("iterations %s / %s:" % (c.label_short(arm), c.label_short(ref)), out)
    for b in c.BREAKPOINTS:
        m = level == b
        print(b, "lambda-s / lambda: %.3f (%d)" % ratio(time_par, solved, "without_noperturb_stall", c.LAM, m),
              " lambda-s / lambda-np: %.3f (%d)" % ratio(time_par, solved, "without_noperturb_stall",
                                                          "without_noperturb", m))
    # lambda-s is not in the file of TRI-p since the hull rerun (common.FIX_FILES)
    var = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS["without_noperturb_stall"][0]))
    ls = var[var["arm"] == "without_noperturb_stall"]
    print("lambda-s: switch fired on %d runs" % int((ls["stall_switches"] > 0).sum()))
    print(ls[ls["stall_switches"] > 0][["instance", "breakpoints", "model_status", "run_time_exact"]].to_string())


if __name__ == "__main__":
    main()
