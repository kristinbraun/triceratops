"""Where the runtime difference between lambda-MIP and TRICERATOPS comes from.

The runtime of a run is its number of iterations times its time per
iteration, so per run

    log(runtime ratio) = log(iteration ratio) + log(time-per-iteration ratio)

and the same holds for the geometric means over a set of runs. All ratios
are lambda-MIP / TRICERATOPS, so values above 1 favour TRICERATOPS.

The decomposition needs complete runs: the iteration count of a run stopped
by the time limit or a crash is not the count the solve needs. It is
therefore taken over the runs that both arms solve with at least one
iteration. That set drops the runs an arm fails on, so the figure also shows
the fair runtime ratio of speedup_breakpoints (all runs solved by at least
one arm, unsolved at the time limit) for comparison; the decomposition
explains the mechanism, the fair ratio is the result.

Writes to figures/ and tables/:

- decomposition_breakpoints: (a) geometric mean of the runtime, iteration
  and time-per-iteration ratio per breakpoint count, with the fair runtime
  ratio, (b) shifted geometric mean (shift ITER_SHIFT) of the iterations per
  simplex phase of both arms on the same runs.
- decomposition_breakpoints_hard: the same on the runs on which the slower
  arm needs at least 1 s (common.hard), unsolved counting with the time
  limit.
- tables/decomposition.csv: the numbers of both panels, column "subset"
  "all" or "hard".
- decomposition_nosetup: panel (a) without the setup time. The run time
  of plot_time_split.RESULTS (run_time_exact, plot_time_split.py) splits
  into iterate, rebuild, dual clean-up and setup; the runtime without setup
  is iterate + rebuild + cleanup. On the runs both arms solve, the figure
  shows the geometric mean ratio of the runtime without setup, of the
  iterations and of the time per iteration without setup, which multiply
  as above, and for reference the total runtime ratio and the fair runtime
  ratio (open circles). The time split comes from the same runs
  (plot_time_split.RESULTS) as status, iterations and
  runtime of TRI and LAM in common.ARMS, so total and runtime without setup
  are measured in the same runs. Both times are floored at TIME_FLOOR.
- tables/decomposition_nosetup.csv: the plotted values, the mean share of
  the setup in the run time of each arm, and for comparison the runtime
  ratio and the fair runtime ratio from the runtime column (columns
  *_hset, named after an earlier input; with both from the same file
  they differ from the plotted ones only by the rounding of runtime).

With the subset ALLBP active (PLOTS_SUBSET=allbp, see common.py)
decomposition_breakpoints_allbp, decomposition_nosetup_allbp and their
tables with the suffix _allbp, without the _hard variants. Both arms solve
every run of ALLBP, so there the fair ratio equals the runtime ratio up to
runs without iterations.

decomposition() and figure() take the pair of arms and the arms of panel
(b) as arguments, ratio_panel() draws panel (a) alone; plot_variants.py
uses them for the variants of TRICERATOPS.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c
import plot_time_split

# simplex phases in the csv files -> label, linestyle; du_ph1 is 0 in every
# run of both arms and is left out. The dual phase 2 iterations come from the
# dual cleanup and from the switches to the dual simplex that the log reports
# as "Forcing change from ..." (columns dual_cleanups and dual_refines).
PHASES = {"pr_ph1": ("primal phase 1", "-"), "pr_ph2": ("primal phase 2", "--"),
          "du_ph2": ("dual phase 2", ":")}


def load_phases(data, arms=c.MAIN_ARMS):
    raw = pd.concat([c._read_arm(arm)[0] for arm in arms])
    return data.merge(raw[["instance", "breakpoints", "arm", *PHASES]],
                      on=["instance", "breakpoints", "arm"], how="left")


def decomposition(data, pair=(c.LAM, c.MAIN_TRI), arms=c.MAIN_ARMS):
    """Ratios pair[0] / pair[1] on the runs both solve, the fair ratio on
    the runs at least one of them solves, and the iterations per phase of
    `arms` on the runs all of them solve."""
    num, den = pair
    cls = c.wide(data, "cls")
    runtime = c.wide(data, "runtime").clip(lower=c.TIME_FLOOR)
    iterations = c.wide(data, "iterations")
    time_par = c.wide(data, "time_par")
    solved = (cls[list(pair)] == c.SOLVED) & (iterations[list(pair)] > 0)
    both = solved.all(axis=1)
    one = (cls[list(pair)] == c.SOLVED).any(axis=1)
    every = ((cls[list(arms)] == c.SOLVED) & (iterations[list(arms)] > 0)).all(axis=1)
    # runs with 0 iterations give inf or nan here; they are not in "both"
    with np.errstate(divide="ignore", invalid="ignore"):
        log_time = np.log(runtime[num] / runtime[den])
        log_iter = np.log(iterations[num] / iterations[den])
        log_fair = np.log(time_par[num] / time_par[den])
    level = cls.index.get_level_values("breakpoints")
    rows = []
    for b in c.BREAKPOINTS:
        m = both & (level == b)
        f = one & (level == b)
        e = every & (level == b)
        row = {"breakpoints": b, "runs_both_solved": int(m.sum()), "runs_all_solved": int(e.sum()),
               "runtime_ratio": np.exp(log_time[m].mean()),
               "iteration_ratio": np.exp(log_iter[m].mean()),
               "time_per_iteration_ratio": np.exp((log_time - log_iter)[m].mean()),
               "runs_fair": int(f.sum()), "runtime_ratio_fair": np.exp(log_fair[f].mean())}
        for phase in PHASES:
            table = c.wide(data, phase)
            for arm in arms:
                row["%s_%s" % (phase, arm)] = c.sgm(table.loc[e, arm], c.ITER_SHIFT)
        rows.append(row)
    return pd.DataFrame(rows)


# colours stand for solvers in every other figure, so the ratios are told
# apart by grey level, marker and linestyle: column, label, colour, marker,
# linestyle
RATIO_SERIES = [("runtime_ratio", "runtime", "#000000", "o", "-"),
                ("iteration_ratio", "iterations", "#8C8C8C", "s", "--"),
                ("time_per_iteration_ratio", "time per iteration", "#4D4D4D", "D", ":")]
# decomposition_nosetup: the same without setup time, the total runtime as a
# light reference
NOSETUP_SERIES = [("runtime_ratio", "runtime incl. setup", "#B3B3B3", "o", "-."),
                  ("runtime_nosetup_ratio", "runtime without setup", "#000000", "o", "-"),
                  ("iteration_ratio", "iterations", "#8C8C8C", "s", "--"),
                  ("time_per_iteration_nosetup_ratio", "time per iteration\nwithout setup", "#4D4D4D", "D", ":")]


def ratio_panel(ax, table, ylabel, title="(a) decomposition of the runtime ratio", series=None):
    series = RATIO_SERIES if series is None else series
    for column, name, colour, mark, style in series:
        ax.plot(c.BREAKPOINTS, table[column], color=colour, marker=mark, linestyle=style, label=name,
                markersize=4, linewidth=1.2)
    ax.plot(c.BREAKPOINTS, table["runtime_ratio_fair"], color="#000000", marker="o", linestyle="none",
            markerfacecolor="white", markersize=6, markeredgewidth=0.9,
            label="runtime incl. unsolved\n(at the time limit)")
    ax.axhline(1.0, color="#999999", linewidth=0.6)
    ax.set_yscale("log")
    # headroom above the largest ratio, room for the legend in the lower
    # right below the smallest one
    values = table[[col for col, *_ in series] + ["runtime_ratio_fair"]].to_numpy()
    top = max(8.0, 1.5 * values.max())
    ax.set_ylim(min(0.25, values.min() / 5.0), top)
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if values.min() / 5.0 <= t < top]
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.minorticks_off()
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=7)
    c.breakpoint_axis(ax)


def figure(table, fig_name, pair=(c.LAM, c.MAIN_TRI), arms=c.MAIN_ARMS, ylabel=None, phase_bottom=0.1):
    fig, axes = plt.subplots(1, 2, figsize=(c.TEXT_WIDTH, 2.7 if len(arms) <= 2 else 3.0), layout="constrained")
    ratio_panel(axes[0], table, ylabel or r"ratio %s / %s" % (c.label(pair[0]), c.label(pair[1])))

    ax = axes[1]
    for phase, (name, style) in PHASES.items():
        for arm in arms:
            ax.plot(c.BREAKPOINTS, table["%s_%s" % (phase, arm)], color=c.color(arm), marker=c.marker(arm),
                    linestyle=style, markersize=3.5, linewidth=1.2,
                    markerfacecolor="white" if c.open_marker(arm) else c.color(arm))
    ax.set_yscale("log")
    values = table[["%s_%s" % (p, a) for p in PHASES for a in arms]].to_numpy()
    if len(arms) > 2:
        # the dual phase 2 lines can come close to 0: legend above the lines
        bottom = min(0.1, max(0.01, 0.5 * values[values > 0].min()))
        top = 30.0 * values.max()
    else:
        # room for the legend below the dual phase 2 lines
        bottom, top = phase_bottom, max(2000.0, 2.0 * values.max())
    ax.set_ylim(bottom, top)
    ax.set_yticks([t for t in (0.01, 0.1, 1, 10, 100, 1000, 10000) if bottom <= t < top])
    ax.set_ylabel("iterations, sgm")
    ax.set_title("(b) iterations per phase")
    arm_handles = [plt.Line2D([], [], color=c.color(arm), marker=c.marker(arm), linestyle="-", markersize=3,
                              markerfacecolor="white" if c.open_marker(arm) else c.color(arm),
                              label=c.label(arm)) for arm in arms]
    phase_handles = [plt.Line2D([], [], color="#555555", linestyle=style, label=name)
                     for name, style in PHASES.values()]
    if len(arms) > 2:
        # more arms than fit into the panel: arms above the figure
        long = max(len(c.label_short(arm)) for arm in arms) > 20
        ncol = 2 if long or len(arms) > 3 else len(arms)
        # row by row in the order of `arms`; matplotlib fills column by column
        order = [i for col in range(ncol) for i in range(col, len(arms), ncol)]
        fig.legend(handles=[arm_handles[i] for i in order], loc="outside upper center", ncol=ncol)
        ax.legend(handles=phase_handles, loc="upper right", fontsize=7)
    else:
        ax.legend(handles=arm_handles + phase_handles, loc="lower center", fontsize=7, ncol=2)
    c.breakpoint_axis(ax)
    c.save(fig, fig_name)


def load_time_split(data):
    """`data` with the run time of plot_time_split.RESULTS (run_time_exact) and
    the run time without setup (runtime_nosetup), status and iterations of
    that file as status_split and iterations_split."""
    split = plot_time_split.load()
    split = split.assign(runtime_nosetup=split["iterate"] + split["rebuild"] + split["cleanup"])
    split = split.rename(columns={"model_status": "status_split", "iterations": "iterations_split"})
    return data.merge(split[["instance", "breakpoints", "arm", "status_split", "iterations_split",
                             "run_time_exact", "runtime_nosetup"]],
                      on=["instance", "breakpoints", "arm"], how="left")


def decomposition_nosetup(data, pair=(c.LAM, c.MAIN_TRI)):
    """Ratios pair[0] / pair[1] of the total runtime, the runtime without
    setup, the iterations and the time per iteration without setup on the
    runs both solve, and the fair runtime ratio, all times from
    plot_time_split.RESULTS (load_time_split)."""
    num, den = pair
    arms = list(pair)
    cls = c.wide(data, "cls")[arms]
    status_split = c.wide(data, "status_split")[arms]
    split_cls = status_split.apply(lambda col: col.map(c.classify)).where(status_split.notna(), c.FAILED)
    mismatch = int((split_cls != cls).to_numpy().sum())
    if mismatch:
        print("WARNING: %d runs with another status class in %s" % (mismatch, plot_time_split.RESULTS))
    iterations = c.wide(data, "iterations")[arms]
    nosetup = c.wide(data, "runtime_nosetup")[arms]
    complete = ((c.wide(data, "iterations_split")[arms] == iterations).all(axis=1)
                & nosetup.notna().all(axis=1))
    nosetup = nosetup.clip(lower=c.TIME_FLOOR)
    total = c.wide(data, "run_time_exact")[arms].clip(lower=c.TIME_FLOOR)
    time_par = total.where(split_cls == c.SOLVED, c.TIME_LIMIT).clip(upper=c.TIME_LIMIT)
    runtime_hset = c.wide(data, "runtime")[arms].clip(lower=c.TIME_FLOOR)
    time_par_hset = c.wide(data, "time_par")[arms]
    both = ((cls == c.SOLVED) & (iterations > 0)).all(axis=1)
    missing = int((both & ~complete).sum())
    if missing:
        print("WARNING: %d runs solved by both without equal iterations or a time split; left out" % missing)
    both &= complete
    one = (cls == c.SOLVED).any(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_total = np.log(total[num] / total[den])
        log_nosetup = np.log(nosetup[num] / nosetup[den])
        log_iter = np.log(iterations[num] / iterations[den])
        log_fair = np.log(time_par[num] / time_par[den])
        log_hset = np.log(runtime_hset[num] / runtime_hset[den])
        log_fair_hset = np.log(time_par_hset[num] / time_par_hset[den])
    # share of the setup in the run time of each arm (unfloored times)
    setup_share = 1.0 - c.wide(data, "runtime_nosetup")[arms] / c.wide(data, "run_time_exact")[arms]
    level = cls.index.get_level_values("breakpoints")
    rows = []
    for b in c.BREAKPOINTS:
        m = both & (level == b)
        f = one & (level == b)
        row = {"breakpoints": b, "runs_both_solved": int(m.sum()),
               "runtime_ratio": np.exp(log_total[m].mean()),
               "runtime_nosetup_ratio": np.exp(log_nosetup[m].mean()),
               "iteration_ratio": np.exp(log_iter[m].mean()),
               "time_per_iteration_ratio": np.exp((log_total - log_iter)[m].mean()),
               "time_per_iteration_nosetup_ratio": np.exp((log_nosetup - log_iter)[m].mean())}
        for arm in arms:
            row["setup_share_%s" % c.label_short(arm)] = setup_share.loc[m, arm].mean()
        row.update({"runs_fair": int(f.sum()), "runtime_ratio_fair": np.exp(log_fair[f].mean()),
                    "runtime_ratio_hset": np.exp(log_hset[m].mean()),
                    "runtime_ratio_fair_hset": np.exp(log_fair_hset[f].mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def nosetup_figure(table, fig_name, pair=(c.LAM, c.MAIN_TRI)):
    fig, ax = plt.subplots(figsize=(c.TEXT_WIDTH, 2.6), layout="constrained")
    ratio_panel(ax, table, r"ratio %s / %s" % (c.label(pair[0]), c.label(pair[1])), title="",
                series=NOSETUP_SERIES)
    # five entries: the legend beside the panel instead of below the lines,
    # so no room is needed below the smallest ratio
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    values = table[[col for col, *_ in NOSETUP_SERIES] + ["runtime_ratio_fair"]].to_numpy()
    bottom, top = min(0.8, values.min() / 1.5), ax.get_ylim()[1]
    ax.set_ylim(bottom, top)
    ax.set_yticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if bottom <= t < top])
    ax.set_yticklabels(["%g" % t for t in ax.get_yticks()])
    fig.legend(handles, labels, loc="outside right center", fontsize=7)
    c.save(fig, fig_name)


def write_table(table, name):
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    name = c.out_name(name)
    table.to_csv(os.path.join(c.TABLE_DIR, name + ".csv"), index=False, float_format="%.4f")
    print("wrote tables/%s.csv" % name)


def main():
    c.setup_style()
    data = load_phases(c.highs_runs(c.load(arms=c.MAIN_ARMS)))

    nosetup = decomposition_nosetup(load_time_split(data))
    nosetup_figure(nosetup, "decomposition_nosetup")
    write_table(nosetup, "decomposition_nosetup")
    print(nosetup.to_string(index=False, float_format="%.3f"))

    subsets = [("all", data)]
    if not c.SUBSET:
        subsets.append(("hard", c.restrict(data, c.hard(data, c.MAIN_ARMS))))
    tables = []
    for subset, part in subsets:
        table = decomposition(part)
        # on ALLBP the dual phase 2 lines go below 1: more room for the legend below them
        figure(table, "decomposition_breakpoints" + ("" if subset == "all" else c.HARD_SUFFIX),
               phase_bottom=0.001 if c.SUBSET else 0.1)
        tables.append(table.assign(subset=subset))
    table = pd.concat(tables, ignore_index=True)
    write_table(table, "decomposition")
    print(table[["subset", "breakpoints", "runs_both_solved", "runtime_ratio", "iteration_ratio",
                 "time_per_iteration_ratio", "runs_fair", "runtime_ratio_fair"]].to_string(index=False))


if __name__ == "__main__":
    main()
