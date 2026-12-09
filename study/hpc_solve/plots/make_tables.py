"""LaTeX and CSV tables that accompany the figures.

Writes to tables/:

- summary.tex / summary.csv: per breakpoint count and arm the number of
  runs, solved, time limit, failed and the shifted geometric mean runtime
  over all runs (unsolved = time limit), plus the factor by which that mean
  exceeds the best arm's at the same breakpoint count; the same mean and
  factor once more on the runs of at least 1 s (common.hard over all arms,
  the same runs for every arm); TRI and the standard solvers
  (common.BENCHMARK_ARMS).
- variants.tex / variants.csv: the same for the four primal simplex arms,
  TRI, lambda-MIP, TRI-p and TRI-ns (common.PRIMAL_ARMS), without the runs
  no HiGHS arm can read (common.highs_runs), the runs of at least 1 s taken
  over these arms; the factor is relative to the best of
  these arms.
- summary_chapter.tex / summary_chapter.csv: summary.tex for the five
  solvers of the paper (common.CHAPTER_ARMS), the runs
  of at least 1 s taken over these arms.
- With the subset ALLBP active (PLOTS_SUBSET=allbp, see common.py) only
  summary_chapter_allbp.tex / .csv, on the runs of the ALLBP instances.
- objective_check.csv: runs solved as Optimal by an arm whose objective
  differs from Gurobi's by more than OBJ_TOL (relative, |a-b| / max(1,|b|)),
  and runs on which the arm and Gurobi disagree on feasibility. These are
  reported only; the figures classify by model status.
"""

import os

import numpy as np
import pandas as pd

import common as c

OBJ_TOL = 1e-6
# Shifted geometric means on fewer runs of at least 1 s than this are not
# printed in the LaTeX tables (shown as a dash); the CSV keeps them. On the
# complete instances only 2 and 18 runs reach 1 s at 10 and 100 breakpoints.
MIN_HARD_RUNS = 30


def summary(data, arms=c.BENCHMARK_ARMS):
    data = data[data["arm"].isin(arms)]
    hard = c.restrict(data, c.hard(data, arms))
    rows = []
    for b in c.BREAKPOINTS:
        for arm in arms:
            part = data[(data["arm"] == arm) & (data["breakpoints"] == b)]
            part_hard = hard[(hard["arm"] == arm) & (hard["breakpoints"] == b)]
            rows.append({
                "breakpoints": b,
                "arm": c.label_short(arm),
                "runs": len(part),
                "solved": int((part["cls"] == c.SOLVED).sum()),
                "time_limit": int((part["cls"] == c.TIMELIMIT).sum()),
                "failed": int((part["cls"] == c.FAILED).sum()),
                "sgm_time": c.sgm(part["time_par"], c.TIME_SHIFT),
                "runs_hard": len(part_hard),
                "sgm_time_hard": c.sgm(part_hard["time_par"], c.TIME_SHIFT),
            })
    table = pd.DataFrame(rows)
    for column in ("sgm_time", "sgm_time_hard"):
        best = table.groupby("breakpoints")[column].transform("min")
        table[column.replace("sgm_time", "sgm_factor")] = table[column] / best
    return table


def to_latex(table):
    # runtimes on the subset ALLBP are mostly below 0.1 s: three decimals, so
    # that the best value per breakpoint count is unique as printed
    digits = 3 if c.SUBSET in ("allbp", "nofail", "complete") else 2
    # on the subset NOFAIL no solver fails, so the column "failed" is left out
    show_failed = c.SUBSET not in ("nofail", "complete")
    if not show_failed:
        assert (table["failed"] == 0).all(), "subset %s with failed runs" % c.SUBSET
    if show_failed:
        lines = [
            # value and factor in two columns without space between them, so that
            # the values stay aligned however wide the factor is
            r"\begin{tabular}{llrrrr@{\enspace}rr@{\enspace}r}",
            r"\toprule",
            r" & & \multicolumn{3}{c}{status} & \multicolumn{4}{c}{sgm runtime [s]} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}",
            r"breakpoints & solver & solved & limit & failed & \multicolumn{2}{c}{all} & \multicolumn{2}{c}{${\geq}\,%g$\,s} \\" % c.MIN_SLOW_TIME,
            r"\midrule",
        ]
    else:
        lines = [
            r"\begin{tabular}{llrrr@{\enspace}rr@{\enspace}r}",
            r"\toprule",
            r" & & \multicolumn{2}{c}{status} & \multicolumn{4}{c}{sgm runtime [s]} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}",
            r"breakpoints & solver & solved & limit & \multicolumn{2}{c}{all} & \multicolumn{2}{c}{${\geq}\,%g$\,s} \\" % c.MIN_SLOW_TIME,
            r"\midrule",
        ]
    def bold(text, best):
        return r"\textbf{%s}" % text if best else text

    def runtime(value, factor, best):
        # as in the dissertation: the best value in bold, every other value
        # followed by its factor relative to the best, small and grey
        if best:
            return bold("%.*f" % (digits, value), True) + " & "
        return r"%.*f & \textcolor{gray}{\scalebox{0.8}{%.2f}}" % (digits, value, factor)

    for b, group in table.groupby("breakpoints", sort=False):
        first = True
        # best value per breakpoint count, compared as printed: most solved
        # runs, smallest shifted geometric mean (on all runs and on >= 1 s)
        most_solved = group["solved"].max()
        best_all = group["sgm_time"].round(digits).min()
        best_hard = group["sgm_time_hard"].round(digits).min()
        # the runs of at least 1 s are the same for every arm
        few_hard = group["runs_hard"].max() < MIN_HARD_RUNS
        for _, row in group.iterrows():
            # abbreviations as in the figures, explained in the table of the arms
            name = row["arm"].replace("lambda", r"$\lambda$")
            # breakpoint count, number of runs and number of runs of at least 1 s
            cell = r"\begin{tabular}[c]{@{}l@{}}%s\\(%d/%d)\end{tabular}" % (
                "{:,}".format(b).replace(",", "{,}"), row["runs"], row["runs_hard"])
            head = r"\multirow{%d}{*}{%s}" % (len(group), cell) if first else ""
            top_all = round(row["sgm_time"], digits) == best_all
            top_hard = round(row["sgm_time_hard"], digits) == best_hard
            status = "%d & %d" % (row["time_limit"], row["failed"]) if show_failed else "%d" % row["time_limit"]
            lines.append("%s & %s & %s & %s & %s & %s \\\\" % (
                head, name, bold("%d" % row["solved"], row["solved"] == most_solved), status,
                runtime(row["sgm_time"], row["sgm_factor"], top_all),
                r"\multicolumn{2}{c}{--}" if few_hard else
                runtime(row["sgm_time_hard"], row["sgm_factor_hard"], top_hard)))
            first = False
        lines.append(r"\midrule" if b != c.BREAKPOINTS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def objective_check(data):
    status = c.wide(data, "status")
    objective = c.wide(data, "objective")
    reference = objective["gurobi"]
    rows = []
    for arm in c.ALL_ARMS:
        if arm == "gurobi":
            continue
        both = (status[arm] == "Optimal") & (status["gurobi"] == "Optimal")
        deviation = (objective[arm] - reference).abs() / np.maximum(1.0, reference.abs())
        flagged = both & (deviation > OBJ_TOL)
        disagree = ((status[arm] == "Optimal") & (status["gurobi"] == "Infeasible")) | \
                   ((status[arm] == "Infeasible") & (status["gurobi"] == "Optimal"))
        for key in status.index[flagged | disagree]:
            rows.append({"instance": key[0], "breakpoints": key[1], "arm": c.label_short(arm),
                         "status": status.at[key, arm], "objective": objective.at[key, arm],
                         "status_gurobi": status.at[key, "gurobi"], "objective_gurobi": reference.at[key],
                         "rel_deviation": deviation.at[key]})
        print("%-28s optimal with Gurobi: %4d, deviation > %g: %3d, feasibility disagreement: %d"
              % (c.label_plain(arm), both.sum(), OBJ_TOL, flagged.sum(), disagree.sum()))
    return pd.DataFrame(rows)


def write_summary(table, name):
    name = c.out_name(name)
    table.to_csv(os.path.join(c.TABLE_DIR, name + ".csv"), index=False, float_format="%.4f")
    with open(os.path.join(c.TABLE_DIR, name + ".tex"), "w", encoding="utf-8") as f:
        f.write(to_latex(table))
    print("wrote tables/%s.tex and tables/%s.csv" % (name, name))


def main():
    data = c.load(arms=c.ALL_ARMS)
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    write_summary(summary(data, c.CHAPTER_ARMS), "summary_chapter")
    if c.SUBSET:
        # on a subset only the table of the chapter
        return
    write_summary(summary(data), "summary")
    if c.has_arms(c.PRIMAL_ARMS):
        write_summary(summary(c.highs_runs(data), c.PRIMAL_ARMS), "variants")
    objective_check(data).to_csv(os.path.join(c.TABLE_DIR, "objective_check.csv"), index=False)
    print("wrote tables/objective_check.csv")


if __name__ == "__main__":
    main()
