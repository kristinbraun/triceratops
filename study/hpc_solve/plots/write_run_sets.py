"""Write the run sets of the paper's computational chapter as plain files, so
that they can be checked without running the evaluation.

Usage: python write_run_sets.py   (PLOTS_DATA=noscale, the default)

Output in run_sets/ next to this script:
- runs_classified.csv: one row per run of the test set (instance,
  breakpoints) and solver of the chapter (CHAPTER_ARMS: TRI, lambda, H13,
  H13-primal, GRB): model status as reported, class (solved = Optimal or
  Infeasible, time limit, failed), objective value, runtime in seconds as
  used in the chapter (for TRI with the computation of the chains),
  iterations. The class
  already applies the two rules below.
- unreadable_runs.csv: the runs that no HiGHS-based solver can read (no
  status and exit code 255 in every HiGHS arm); failures of TRI, lambda, H13
  and H13-primal.
- status_conflict_runs.csv: the runs on which the solvers contradict each
  other on feasibility; failures of every solver.
- nofail_runs.csv: the runs on which none of the five solvers fails (time
  limits allowed), chosen per breakpoint count (Table 7.2, Figs. 7.1, 7.2).
- complete_instances.txt: the instances with a run at all four breakpoint
  counts, all of them in nofail_runs.csv (Table 7.3).
- decomposition_instances.txt: the complete instances that TRI and lambda
  solve at every breakpoint count (Fig. 7.3).
"""

import os

import pandas as pd

import common as c

OUT = os.path.join(c.HERE, "run_sets")


def write_keys(keys, name):
    frame = pd.DataFrame(sorted(keys), columns=["instance", "breakpoints"])
    frame.to_csv(os.path.join(OUT, name), index=False)
    return len(frame)


def write_list(items, name):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        for item in sorted(items):
            fh.write(item + "\n")
    return len(items)


def main():
    os.makedirs(OUT, exist_ok=True)
    c.set_subset("")
    data = c.load(c.CHAPTER_ARMS, verbose=False)
    data = data.copy()
    data["solver"] = data["arm"].map(c.label_plain)
    data = data.rename(columns={"cls": "class"})
    data.sort_values(["instance", "breakpoints", "arm"]).to_csv(
        os.path.join(OUT, "runs_classified.csv"), index=False,
        columns=["instance", "breakpoints", "solver", "arm", "status", "class", "objective", "runtime",
                 "iterations"])
    print("runs_classified.csv: %d rows" % len(data))
    print("unreadable_runs.csv: %d runs" % write_keys(c.UNREADABLE, "unreadable_runs.csv"))
    print("status_conflict_runs.csv: %d runs" % write_keys(c.STATUS_CONFLICT_RUNS, "status_conflict_runs.csv"))
    nofail = c.nofail_runs()
    print("nofail_runs.csv: %d runs" % write_keys(nofail, "nofail_runs.csv"))
    for bp in c.BREAKPOINTS:
        print("  %5d breakpoints: %d runs" % (bp, sum(1 for _, b in nofail if b == bp)))
    print("complete_instances.txt: %d instances" % write_list(c.complete_instances(), "complete_instances.txt"))
    print("decomposition_instances.txt: %d instances"
          % write_list(c.allbp_instances(), "decomposition_instances.txt"))


if __name__ == "__main__":
    main()
