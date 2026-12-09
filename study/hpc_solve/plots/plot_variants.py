"""Options of TRICERATOPS, switched one at a time.

TRICERATOPS without bound perturbation (common.TRI) is the arm of the
comparison with lambda-MIP and the standard solvers. Starting from it, one
option is switched at a time, all with the update limit unset (HiGHS
default):

- bound perturbation on (the default of HiGHS and the option of lambda-MIP):
  TRIP against TRI (common.PERTURBATION_ARMS)
- phase-2 bound shifting off: TRI against TRINS ("with_noshift",
  common.SHIFT_ARMS)

The runs no HiGHS arm can read are left out (common.highs_runs).

The conventions of common.py hold (unsolved at the time limit, failures
never help). Writes to figures/ and tables/:

- perturbation_breakpoints, shift_breakpoints: (a) decomposition of the
  runtime ratio of the pair (option on / off) into iteration and
  time-per-iteration ratio on the runs both solve, with the fair runtime
  ratio, (b) iterations per simplex phase of the arms of the comparison on
  the runs both solve (as plot_decomposition.py).
- the same with suffix _hard on the runs of at least 1 s of the arms of the
  comparison (common.hard).
- tables/variants_counts.csv: per breakpoint count and arm the runs with time
  limit, with time limit after fewer than STALL_ITERATIONS iterations, with
  status Unknown, with a taboo exit, the solved runs with a dual cleanup and
  with dual phase 2 iterations, the runs only this arm or only TRICERATOPS
  solves, and the fair runtime ratio of lambda-MIP to the arm.
- tables/variants_decomposition.csv: the numbers of the figures, columns
  "comparison" and "subset" ("all" or "hard").

The status table of the four primal arms is tables/variants.tex (make_tables.py),
the runtime profiles profile_runtime_perturbation and profile_runtime_shift
(plot_performance_profiles.py).
"""

import os

import numpy as np
import pandas as pd

import common as c
import plot_decomposition as dec

# a run that ends at the time limit after fewer iterations has spent more
# than 0.18 s per iteration, far more than the median time per iteration of
# any arm on its solved runs (at most a few ms); such a run stopped
# progressing
STALL_ITERATIONS = 20000
# name -> pair (option on, option off), arms of panel (b), ylabel
COMPARISONS = {
    "perturbation": ((c.TRIP, c.TRI), c.PERTURBATION_ARMS, "ratio with / without perturbation"),
    "shift": ((c.TRI, c.TRINS), c.SHIFT_ARMS, "ratio with / without shift"),
}
EVENTS = ("taboo_exits", "dual_cleanups", "dual_refines")


def counts(data, arms):
    status = c.wide(data, "status")
    cls = c.wide(data, "cls")
    iterations = c.wide(data, "iterations")
    time_par = c.wide(data, "time_par")
    events = {column: c.wide(data, column) for column in EVENTS + ("du_ph2",)}
    level = status.index.get_level_values("breakpoints")
    rows = []
    for b in c.BREAKPOINTS:
        m = level == b
        solved = cls[m] == c.SOLVED
        for arm in arms:
            limit = status.loc[m, arm] == "Time limit reached"
            row = {"breakpoints": b, "arm": c.label_short(arm),
                   "solved": int(solved[arm].sum()),
                   "time_limit": int(limit.sum()),
                   "time_limit_stalled": int((limit & (iterations.loc[m, arm] < STALL_ITERATIONS)).sum()),
                   "unknown": int((status.loc[m, arm] == "Unknown").sum()),
                   "taboo_exit": int((events["taboo_exits"].loc[m, arm] > 0).sum()),
                   "solved_with_dual_cleanup": int((solved[arm] & (events["dual_cleanups"].loc[m, arm] > 0)).sum()),
                   "solved_with_dual_phase2": int((solved[arm] & (events["du_ph2"].loc[m, arm] > 0)).sum()),
                   "only_this_vs_tri": int((solved[arm] & ~solved[c.TRI]).sum()),
                   "only_tri_vs_this": int((~solved[arm] & solved[c.TRI]).sum())}
            lam = c.LAM
            if arm != lam:
                # runs at least one of the two solves, unsolved at the time
                # limit; ratio of the shifted geometric means (summary
                # measure of the paper)
                one = solved[[lam, arm]].any(axis=1)
                row["speedup_lambda_fair"] = (c.sgm(time_par.loc[m, lam][one], c.TIME_SHIFT)
                                              / c.sgm(time_par.loc[m, arm][one], c.TIME_SHIFT))
                row["runs_fair"] = int(one.sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    c.setup_style()
    arms = c.PRIMAL_ARMS
    if not c.has_arms(arms):
        print("no results of %s in data set %s, skipped" % (", ".join(a for a in arms if a not in c.ARMS), c.DATASET))
        return
    data = dec.load_phases(c.highs_runs(c.load(arms=arms)), arms)
    raw = pd.concat([c._read_arm(arm)[0] for arm in arms])
    data = data.merge(raw[["instance", "breakpoints", "arm", *EVENTS]],
                      on=["instance", "breakpoints", "arm"], how="left")
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    table = counts(data, arms)
    table.to_csv(os.path.join(c.TABLE_DIR, "variants_counts.csv"), index=False, float_format="%.4f")
    print("wrote tables/variants_counts.csv")
    print(table.to_string(index=False))

    tables = []
    for name, (pair, group, ylabel) in COMPARISONS.items():
        hard = c.restrict(data, c.hard(data, group))
        for subset, part in (("all", data), ("hard", hard)):
            table = dec.decomposition(part, pair, group)
            dec.figure(table, name + "_breakpoints" + ("" if subset == "all" else c.HARD_SUFFIX), pair, group, ylabel)
            tables.append(table.assign(comparison=name, subset=subset))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(os.path.join(c.TABLE_DIR, "variants_decomposition.csv"), index=False, float_format="%.4f")
    print("wrote tables/variants_decomposition.csv")
    columns = ["comparison", "subset", "breakpoints", "runs_both_solved", "runtime_ratio", "iteration_ratio",
               "time_per_iteration_ratio", "runs_fair", "runtime_ratio_fair"]
    print(table[columns].to_string(index=False))


if __name__ == "__main__":
    main()
