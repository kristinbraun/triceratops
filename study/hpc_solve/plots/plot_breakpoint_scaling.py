"""How runtime, failures and time per iteration develop with the breakpoints.

Every comparison uses the same runs for all arms, and an unsolved run never
helps an arm: in runtime means and ratios it counts with the time limit.

Writes to figures/:

- scaling_main: TRICERATOPS (TRI) and lambda-MIP, without the runs no HiGHS
  arm can read, (a) shifted geometric mean of
  the runtime, unsolved runs at the time limit, (b) median and quartiles of
  the time per iteration. (b) uses every run on which both arms report
  iterations and a runtime, whatever the final status, since the cost of an
  iteration is defined for unfinished runs as well.
- scaling_benchmark: TRI and the standard solvers (common.BENCHMARK_ARMS), (a) shifted geometric
  mean of the runtime as above, (b) share of unsolved runs, which explains
  jumps in (a).
  Both use only instances that have a model at all four breakpoint counts,
  so every point is taken over the same instances.
- scaling_benchmark_chapter: scaling_benchmark for the arms of the short
  chapter only (common.CHAPTER_ARMS: TRI, lambda-MIP, H13, GRB).
- scaling_main_hard, scaling_benchmark_hard, scaling_benchmark_chapter_hard: the same on the instances whose
  run at 10 breakpoints is a run of at least 1 s (common.hard over the arms
  of the figure), so that the instances stay the same along the breakpoint
  axis.
- speedup_breakpoints: distribution of the runtime ratio
  lambda-MIP / TRI on the runs of summary_chapter (all runs, unreadable and
  unsolved runs at the time limit); once for all runs
  and once for those on which the slowest of common.CHAPTER_ARMS needs at
  least 1 s, the runs of at least 1 s of summary_chapter. Ratios beyond
  10^(+-RATIO_CLIP) are drawn at the edge. The number above each box is the
  summary measure of the paper: the ratio
  of the shifted geometric means (shift c.TIME_SHIFT) of lambda-MIP and TRI
  over the runs of the box, unclipped. The same numbers go to
  tables/speedup_breakpoints.csv, together with the unshifted geometric
  mean of the per-run ratios used before.

With the subset ALLBP active (PLOTS_SUBSET=allbp, see common.py) only
scaling_benchmark_chapter_allbp and speedup_breakpoints_allbp, on the runs
of the ALLBP instances; every run there is solved by both TRI and lambda-MIP.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

MIN_SLOW_TIME = c.MIN_SLOW_TIME
RATIO_CLIP = 3.0


def common_instances(data):
    counts = data.groupby("instance")["breakpoints"].nunique()
    return set(counts[counts == len(c.BREAKPOINTS)].index)


def runtime_panel(ax, data, arms):
    for arm in arms:
        part = data[data["arm"] == arm]
        means = [c.sgm(part.loc[part["breakpoints"] == b, "time_par"], c.TIME_SHIFT) for b in c.BREAKPOINTS]
        ax.plot(c.BREAKPOINTS, means, **c.line_style(arm))
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    if high / low < 30:
        # less than about one and a half decades: label 1, 2, 5 of every decade
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("runtime [s]")
    ax.set_title("runtime, sgm")


def unsolved_panel(ax, data, arms):
    for arm in arms:
        part = data[data["arm"] == arm]
        shares = [100.0 * (part.loc[part["breakpoints"] == b, "cls"] != c.SOLVED).mean() for b in c.BREAKPOINTS]
        ax.plot(c.BREAKPOINTS, shares, **c.line_style(arm))
    ax.set_ylim(bottom=0.0)
    ax.set_ylabel("unsolved runs [%s]" % c.pct())
    ax.set_title("time limit or failure")


def time_per_iteration_panel(ax, data, arms):
    main = data[data["arm"].isin(arms)]
    iterated = (main["iterations"] > 0) & main["runtime"].notna()
    ok = iterated.groupby([main["instance"], main["breakpoints"]]).all()
    ok = ok[ok].index
    main = main.set_index(["instance", "breakpoints"]).loc[ok].reset_index()
    for arm in arms:
        part = main[main["arm"] == arm]
        per_iter = 1e3 * part["runtime"].clip(lower=c.TIME_FLOOR) / part["iterations"]
        grouped = per_iter.groupby(part["breakpoints"])
        q25, q50, q75 = (grouped.quantile(q).reindex(c.BREAKPOINTS) for q in (0.25, 0.5, 0.75))
        ax.fill_between(c.BREAKPOINTS, q25, q75, color=c.color(arm), alpha=0.18, linewidth=0)
        ax.plot(c.BREAKPOINTS, q50, **c.line_style(arm))
    ax.set_yscale("log")
    ax.set_ylabel("time per iteration [ms]")
    ax.set_title("time per iteration")
    return len(ok)


# figure name -> arms and panels
SCALING = {
    "scaling_main": (c.MAIN_ARMS, (runtime_panel, time_per_iteration_panel)),
    "scaling_benchmark": (c.BENCHMARK_ARMS, (runtime_panel, unsolved_panel)),
    "scaling_benchmark_chapter": (c.CHAPTER_ARMS, (runtime_panel, unsolved_panel)),
}
# the figures written on a subset (common.SUBSET)
SUBSET_SCALING = ("scaling_benchmark_chapter",)


def scaling_figure(data, name, hard=False):
    arms, panels = SCALING[name]
    data = data[data["arm"].isin(arms)]
    if all(arm in c.HIGHS_ARMS for arm in arms):
        # a comparison of HiGHS arms only: without the runs no HiGHS arm reads
        data = c.highs_runs(data)
    keep = common_instances(data)
    if hard:
        runs = c.hard(data, arms)
        keep &= set(runs[runs.get_level_values("breakpoints") == c.BREAKPOINTS[0]].get_level_values("instance"))
    data = data[data["instance"].isin(keep)]
    fig, axes = plt.subplots(1, len(panels), figsize=(c.TEXT_WIDTH, 2.6), layout="constrained")
    for k, (ax, panel) in enumerate(zip(axes, panels)):
        runs = panel(ax, data, arms)
        ax.set_title("(%s) %s" % ("abc"[k], ax.get_title()))
        c.breakpoint_axis(ax)
    c.fig_legend(fig, axes[0])
    name += c.HARD_SUFFIX if hard else ""
    c.save(fig, name)
    print("%s: %d instances with a model at every breakpoint count%s"
          % (c.out_name(name), len(keep), "; time per iteration on %d runs" % runs if runs else ""))


def sgm_ratio(part):
    """Ratio of the shifted geometric means lambda-MIP / TRI over the runs
    of `part` (columns c.LAM and c.MAIN_TRI, times with unsolved runs at
    the time limit)."""
    return c.sgm(part[c.LAM], c.TIME_SHIFT) / c.sgm(part[c.MAIN_TRI], c.TIME_SHIFT)


def speedup_figure(data):
    # the runs of summary_chapter: every run
    # of the test set, unreadable and unsolved runs at the time limit, and as
    # runs of at least 1 s those on which the slowest of common.CHAPTER_ARMS
    # needs at least MIN_SLOW_TIME, so that every ratio can be recomputed from
    # the table of the chapter
    main = data[data["arm"].isin(c.MAIN_ARMS)]
    table = c.wide(main, "time_par").reset_index()
    table["speedup"] = table[c.LAM] / table[c.MAIN_TRI]
    hard = c.hard(data[data["arm"].isin(c.CHAPTER_ARMS)], c.CHAPTER_ARMS)
    table["hard"] = pd.MultiIndex.from_frame(table[["instance", "breakpoints"]]).isin(hard)

    fig, ax = plt.subplots(figsize=(0.8 * c.TEXT_WIDTH, 2.6), layout="constrained")
    groups = [("all runs", lambda t: t, -0.21, "#8C8C8C"),
              (r"slowest solver needs $\geq %g$\,s" % MIN_SLOW_TIME, lambda t: t[t["hard"]], 0.21, c.color(c.MAIN_TRI))]
    for name, select, offset, colour in groups:
        values, positions = [], []
        for k, b in enumerate(c.BREAKPOINTS):
            runs = select(table[table["breakpoints"] == b])
            part = runs["speedup"].to_numpy()
            values.append(np.clip(np.log10(part), -RATIO_CLIP, RATIO_CLIP))
            positions.append(k + offset)
            ax.text(k + offset, RATIO_CLIP + 0.25, r"%.2f" % sgm_ratio(runs), ha="center", va="bottom", fontsize=7,
                    color=colour)
            ax.text(k + offset, -RATIO_CLIP - 0.25, r"%d" % len(part), ha="center", va="top", fontsize=7, color=colour)
        box = ax.boxplot(values, positions=positions, widths=0.3, patch_artist=True, showfliers=True,
                         flierprops={"marker": ".", "markersize": 2, "markeredgecolor": colour},
                         medianprops={"color": "black", "linewidth": 0.9},
                         whiskerprops={"color": colour, "linewidth": 0.7},
                         capprops={"color": colour, "linewidth": 0.7},
                         boxprops={"edgecolor": colour, "linewidth": 0.7})
        for patch in box["boxes"]:
            patch.set_facecolor(matplotlib.colors.to_rgba(colour, 0.3))
        ax.plot([], [], color=colour, linewidth=5, alpha=0.45, solid_capstyle="butt", label=name)
    ax.axhline(0.0, color="#333333", linewidth=0.6)
    ax.set_xticks(range(len(c.BREAKPOINTS)))
    ax.set_xticklabels([c.breakpoint_power(b) for b in c.BREAKPOINTS])
    ax.set_xlabel("breakpoints")
    ticks = list(range(-int(RATIO_CLIP), int(RATIO_CLIP) + 1))
    ax.set_yticks(ticks)
    ax.set_yticklabels([r"$10^{%d}$" % t for t in ticks])
    ax.set_ylim(-RATIO_CLIP - 0.75, RATIO_CLIP + 0.75)
    ax.set_ylabel("runtime ratio\n%s / %s" % (c.label(c.LAM), c.label(c.MAIN_TRI)))
    fig.legend(loc="outside upper center", ncol=2)
    c.save(fig, "speedup_breakpoints")
    return table


def main():
    c.setup_style()
    data = c.load()
    for name in SCALING:
        if c.SUBSET and name not in SUBSET_SCALING:
            continue
        scaling_figure(data, name)
        if not c.SUBSET:
            scaling_figure(data, name, hard=True)
    table = speedup_figure(data)
    print("runtime ratio lambda-MIP / TRI (runs of summary_chapter, unsolved = time limit):")
    rows = []
    for b in c.BREAKPOINTS:
        part = table[table["breakpoints"] == b]
        for runs, label in ((part, "all"), (part[part["hard"]], "hard")):
            rows.append({"breakpoints": b, "runs": label, "n": len(runs), "sgm_ratio": round(sgm_ratio(runs), 3),
                         "gm_per_run_ratio": round(float(np.exp(np.log(runs["speedup"]).mean())), 3)})
            print("  %5d breakpoints, %s: sgm ratio %.3f, gm of per-run ratios %.3f (n=%d)"
                  % (b, label, rows[-1]["sgm_ratio"], rows[-1]["gm_per_run_ratio"], len(runs)))
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    name = c.out_name("speedup_breakpoints")
    pd.DataFrame(rows).to_csv(os.path.join(c.TABLE_DIR, name + ".csv"), index=False)
    print("wrote tables/%s.csv" % name)


if __name__ == "__main__":
    main()
