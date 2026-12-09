"""Runtime of TRICERATOPS against lambda-MIP, one point per run.

Writes figures/scatter_runtime_main with one panel per breakpoint count.
Points below the diagonal are faster with TRICERATOPS. Runs that an arm does
not solve are drawn on the line "unsolved" outside the time limit. Runs that
neither arm solves are left out. The panel title gives the number of runs
each arm is faster on and the number that neither solves. The grey square
holds the runs outside the subset of at least 1 s (both arms below
MIN_SLOW_TIME); the counts on that subset are printed.
"""

import matplotlib.pyplot as plt
import numpy as np

import common as c

UNSOLVED = 3.0 * c.TIME_LIMIT


def main():
    c.setup_style()
    data = c.highs_runs(c.load(arms=c.MAIN_ARMS))
    table = c.wide(data, "time_eff").reset_index()
    either = np.isfinite(table[c.MAIN_TRI]) | np.isfinite(table[c.LAM])

    fig, axes = plt.subplots(2, 2, figsize=(c.TEXT_WIDTH, c.TEXT_WIDTH), sharex=True, sharey=True,
                             layout="constrained")
    lo, hi = c.TIME_FLOOR / 1.5, UNSOLVED * 1.6
    grid = np.array([lo, hi])
    ticks = [1e-2, 1e-1, 1, 10, 100, 1000, UNSOLVED]
    # every second power labelled, so that the last one does not run into "unsolved"
    tick_labels = [r"$10^{-2}$", "", r"$10^{0}$", "", r"$10^{2}$", "", "unsolved"]
    for ax, b in zip(axes.flat, c.BREAKPOINTS):
        at_b = table["breakpoints"] == b
        part = table[at_b & either]
        x = part[c.LAM].replace(np.inf, UNSOLVED)
        y = part[c.MAIN_TRI].replace(np.inf, UNSOLVED)
        faster = int((y < x).sum())
        slower = int((y > x).sum())
        ax.fill_between([lo, c.MIN_SLOW_TIME], lo, c.MIN_SLOW_TIME, color="#EEEEEE", linewidth=0, zorder=0)
        slow = np.maximum(x, y) >= c.MIN_SLOW_TIME
        print("%5d breakpoints, runs of at least %g s: %d, faster: TRICERATOPS %d, lambda-MIP %d"
              % (b, c.MIN_SLOW_TIME, slow.sum(), (slow & (y < x)).sum(), (slow & (y > x)).sum()))
        ax.scatter(x, y, s=6, color=c.color(c.MAIN_TRI), linewidths=0, alpha=0.6)
        ax.plot(grid, grid, color="#333333", linewidth=0.7)
        for factor in (10.0, 0.1):
            ax.plot(grid, grid * factor, color="#999999", linewidth=0.5, linestyle="--")
        ax.axvline(c.TIME_LIMIT, color="#BBBBBB", linewidth=0.5, linestyle=":")
        ax.axhline(c.TIME_LIMIT, color="#BBBBBB", linewidth=0.5, linestyle=":")
        ax.set_title("%s (%d runs)\nfaster: %s %d, %s %d\nneither solves: %d"
                     % (c.breakpoint_title(b), int(at_b.sum()), c.label(c.MAIN_TRI), faster,
                        c.label(c.LAM), slower, int((at_b & ~either).sum())), fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels)
        ax.minorticks_off()
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel(r"runtime %s [s]" % c.label(c.LAM))
    for ax in axes[:, 0]:
        ax.set_ylabel(r"runtime %s [s]" % c.label(c.MAIN_TRI))
    c.save(fig, "scatter_runtime_main")


if __name__ == "__main__":
    main()
