"""Termination status per breakpoint count.

Writes, one panel per breakpoint count and one stacked bar per arm with the
shares solved, time limit and failed:

- figures/status_main: TRI and lambda-MIP (common.MAIN_ARMS),
- figures/status_settings: TRI, TRI-p and TRI-ns (common.SETTINGS_ARMS),
  both without the runs no HiGHS arm can read (common.highs_runs),
- figures/status_benchmark: TRI and the standard solvers (common.BENCHMARK_ARMS),

and each once more with suffix _hard on the runs on which the slowest of
the compared arms needs at least 1 s (common.hard).
"""

import matplotlib.pyplot as plt

import common as c

# failures in grey: they are mostly runs HiGHS cannot handle, not a verdict
CLASS_COLORS = {c.SOLVED: "#4C9F70", c.TIMELIMIT: "#E3B23C", c.FAILED: "#B5B5B5"}


def status_figure(data, arms, name):
    """Stacked bars over the full range 0 to 100 %, so that small
    differences are not magnified; the number of solved runs is written into
    each bar."""
    data = data[data["arm"].isin(arms)]
    counts = data.groupby(["breakpoints", "arm", "cls"]).size().unstack(fill_value=0)
    for cls in CLASS_COLORS:
        if cls not in counts:
            counts[cls] = 0
    arms = list(arms)[::-1]

    height = 1.0 + 0.2 * len(arms)
    fig, axes = plt.subplots(1, 4, figsize=(c.TEXT_WIDTH, height), sharey=True, layout="constrained")
    for ax, b in zip(axes, c.BREAKPOINTS):
        part = counts.loc[b].reindex(arms)
        total = part.sum(axis=1)
        left = 0.0
        for cls, colour in CLASS_COLORS.items():
            share = part[cls] / total
            ax.barh(range(len(arms)), share, left=left, color=colour, height=0.7, label=cls,
                    edgecolor="white", linewidth=0.4)
            left = left + share
        for k, arm in enumerate(arms):
            ax.text(0.03, k, "%d" % part.loc[arm, c.SOLVED], ha="left", va="center", fontsize=7, color="white")
        ax.set_title("%s\n(%d runs)" %(c.breakpoint_title(b), int(total.iloc[0])), fontsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50", "100"])
    axes[0].set_yticks(range(len(arms)))
    axes[0].set_yticklabels([c.label(a) for a in arms])
    fig.supxlabel("share of runs [%s]; numbers: solved runs" % c.pct(), fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    c.save(fig, name)


def main():
    c.setup_style()
    data = c.load()
    for arms, name in ((c.MAIN_ARMS, "status_main"), (c.SETTINGS_ARMS, "status_settings"),
                       (c.BENCHMARK_ARMS, "status_benchmark")):
        if not c.has_arms(arms):
            continue
        part = data[data["arm"].isin(arms)]
        if all(arm in c.HIGHS_ARMS for arm in arms):
            part = c.highs_runs(part)
        status_figure(part, arms, name)
        status_figure(c.restrict(part, c.hard(part, arms)), arms, name + c.HARD_SUFFIX)


if __name__ == "__main__":
    main()
