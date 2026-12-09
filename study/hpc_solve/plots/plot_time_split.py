"""Where the run time of the primal simplex goes, and how each part grows
with the breakpoints.

Input: the CSV of TRI and LAM in common.ARMS, the same runs whose status,
iterations and runtime the other scripts read. HiGHS logs how its run time
(run_time_exact, the exact value of "HiGHS run time") splits into

    iterate   HEkkPrimal::iterate(), the primal iterations,
    rebuild   HEkkPrimal::rebuild(), INVERT and the recomputation after it,
    cleanup   the dual simplex that cleans up after the primal one,
    setup     the rest: scaling, basis and factor setup, the KKT check after
              the solve and the other one-off work over all columns.

The time per iteration of plot_slopes.py is measured three ways:

    total          run_time_exact / iterations, as in plot_slopes.py,
    without setup  (iterate + rebuild + cleanup) / iterations,
    iterations     iterate / primal iterations (pr_ph1 + pr_ph2).

The slope s between two breakpoint counts and the bound of a logarithmic
growth are those of plot_slopes.py. Runs and their selection are those of
plot_slopes.py too: every run on which both main arms report iterations,
whatever the final status, and a pair of breakpoint counts of an instance
only if both arms need at least MIN_RUNTIME at both counts. The same pairs
serve all three measures. The variant with MIN_SLOW_TIME (1 s) instead of
MIN_RUNTIME is written with HARD_SUFFIX. Since run_time_exact is exact, the
slope table is also given for the lower thresholds in THRESHOLDS (0.01 s and
none); the shorter runs are dominated by setup and rebuild and are noisier.

Writes figures/time_split_slopes, figures/time_split_shares,
tables/time_split_slopes.csv and tables/time_split_shares.csv (and the _hard
variants, except for time_split_growth), figures/time_split_growth, and tables/time_split_slopes_thresholds.csv.

time_split_slopes: (a) TRICERATOPS (TRI), (b) lambda-MIP: distribution of s per
    decade for the three measures.
time_split_shares: mean share of the four parts in the run time per
    breakpoint count, every run weighted equally, on the runs where both
    arms need at least MIN_RUNTIME.
time_split_growth: scaling_main (b) and slopes_time_per_iteration (b) for
    the time of the primal iterations alone: (a) median and interquartile
    range of the time per primal iteration on the instances with a model at
    every breakpoint count, on the runs on which both arms iterate, whatever
    their status; (b) median growth t(kappa) / t(10) of the three measures on
    the instances whose pairs qualify at all four breakpoint counts, with
    the references kappa / 10 and log(kappa) / log(10).

With the subset ALLBP active (PLOTS_SUBSET=allbp, see common.py), load()
keeps the ALLBP instances only and main() writes time_split_slopes_allbp and
tables/time_split_slopes_allbp.csv, with the pair selection above
(MIN_RUNTIME) unchanged.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c
from plot_slopes import MIN_RUNTIME, SLOPE_CLIP, log_bound

# TRI and LAM with the time split, from the same runs as their status,
# iterations and runtime in common.ARMS
RESULTS = c.ARMS[c.MAIN_TRI][0]
PARTS = ("iterate", "rebuild", "cleanup", "setup")
MEASURES = ("total", "without_setup", "iterations")
MEASURE_LABELS = {"total": "total", "without_setup": "without setup", "iterations": "iterations only"}
# fill of the boxes per measure: from the full run time to the iterations alone
MEASURE_ALPHA = {"total": 0.6, "without_setup": 0.25, "iterations": 0.0}
# minimum run times of the slope table across thresholds: run_time_exact is
# exact, so MIN_RUNTIME is needed only against the noise of very short runs
THRESHOLDS = (MIN_RUNTIME, 0.01, 0.0)
# slope figure without a runtime threshold: every pair of breakpoint counts of
# an instance on which both arms iterate (time_split_slopes_all, and
# time_split_slopes_all_allbp on the subset)
ALL_SUFFIX = "_all"


def load():
    """One row per (instance, breakpoints, arm) of the test set with the four
    parts of the run time and the three times per iteration."""
    frame = pd.read_csv(os.path.join(c.DATA_DIR, RESULTS), dtype={"model_status": str, "instance": str})
    frame = frame[frame["arm"].isin(c.MAIN_ARMS)].copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.sort_values("time").drop_duplicates(["instance", "breakpoints", "arm"], keep="last")
    # the chain time of TRI is inside its run time and so its setup (hull rerun,
    # common.HULL_IN_RUNTIME); add_hull adds nothing there
    frame = c.add_hull(frame, ("runtime", "run_time_exact"))
    frame = frame.merge(c.test_keys(), on=["instance", "breakpoints"])
    frame = c.restrict_subset(frame)
    frame = frame[(frame["iterations"] > 0) & frame["run_time_exact"].notna()].copy()
    frame["setup"] = (frame["run_time_exact"] - frame["iterate_time"] - frame["rebuild_time"]
                      - frame["cleanup_time"]).clip(lower=0.0)
    for part in PARTS[:3]:
        frame[part] = frame[part + "_time"]
    primal = frame["pr_ph1"] + frame["pr_ph2"]
    frame["total"] = frame["run_time_exact"] / frame["iterations"]
    frame["without_setup"] = (frame["iterate"] + frame["rebuild"] + frame["cleanup"]) / frame["iterations"]
    frame["iterations_tpi"] = np.where(primal > 0, frame["iterate"] / primal.where(primal > 0), np.nan)
    return frame


def pair_table(frame, min_runtime):
    """Times per iteration of both arms, indexed by (instance, breakpoints),
    on the runs where both arms need at least min_runtime."""
    ok = frame[frame["run_time_exact"] >= min_runtime]
    columns = {"total": "total", "without_setup": "without_setup", "iterations": "iterations_tpi"}
    table = ok.set_index(["instance", "breakpoints", "arm"])[list(columns.values())]
    table.columns = list(columns)
    table = table.unstack("arm")
    return table.dropna()


def slopes(table):
    rows = []
    for lo, hi in zip(c.BREAKPOINTS[:-1], c.BREAKPOINTS[1:]):
        a = table.xs(lo, level="breakpoints")
        b = table.xs(hi, level="breakpoints")
        idx = a.index.intersection(b.index)
        s = np.log(b.loc[idx] / a.loc[idx]) / np.log(hi / lo)
        s["low"], s["high"] = lo, hi
        rows.append(s)
    return pd.concat(rows)


def slope_table(s):
    rows = []
    for lo, hi in zip(c.BREAKPOINTS[:-1], c.BREAKPOINTS[1:]):
        part = s[s["low"] == lo]
        row = {"low": lo, "high": hi, "instances": len(part), "log_bound": log_bound(lo, hi)}
        for arm in c.MAIN_ARMS:
            for m in MEASURES:
                for q in (0.25, 0.5, 0.75):
                    row["%s_%s_q%d" % (arm, m, round(100 * q))] = part[(m, arm)].quantile(q)
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_table(frame):
    """The slope table for each of THRESHOLDS, one block of rows each."""
    blocks = []
    for min_runtime in THRESHOLDS:
        out = slope_table(slopes(pair_table(frame, min_runtime)))
        out.insert(0, "min_runtime", min_runtime)
        blocks.append(out)
    return pd.concat(blocks, ignore_index=True)


def share_table(frame, min_runtime):
    both = frame[frame["run_time_exact"] >= min_runtime]
    both = both.groupby(["instance", "breakpoints"]).filter(lambda g: g["arm"].nunique() == len(c.MAIN_ARMS))
    rows = []
    for (arm, b), g in both.groupby(["arm", "breakpoints"]):
        row = {"arm": arm, "breakpoints": b, "runs": len(g)}
        for part in PARTS:
            row[part] = (g[part] / g["run_time_exact"]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def slope_figure(s, name):
    fig, axes = plt.subplots(1, 2, figsize=(c.TEXT_WIDTH, 2.9), layout="constrained", sharey=True)
    pairs = list(zip(c.BREAKPOINTS[:-1], c.BREAKPOINTS[1:]))
    linear = {"color": "#999999", "linewidth": 0.8, "linestyle": "--"}
    logarithmic = {"color": "#333333", "linewidth": 0.9, "linestyle": (0, (1, 1))}
    step = 0.72 / len(MEASURES)
    for ax, arm, title in zip(axes, c.MAIN_ARMS, ("(a)", "(b)")):
        colour = c.color(arm)
        for j, m in enumerate(MEASURES):
            offset = -0.36 + step * (j + 0.5)
            values = [s.loc[s["low"] == lo, (m, arm)].dropna().to_numpy() for lo, _ in pairs]
            positions = [k + offset for k in range(len(pairs))]
            box = ax.boxplot([np.clip(v, *SLOPE_CLIP) for v in values], positions=positions, widths=0.8 * step,
                             patch_artist=True, showfliers=True,
                             flierprops={"marker": ".", "markersize": 2, "markeredgecolor": colour},
                             medianprops={"color": "black", "linewidth": 0.9},
                             whiskerprops={"color": colour, "linewidth": 0.7},
                             capprops={"color": colour, "linewidth": 0.7},
                             boxprops={"edgecolor": colour, "linewidth": 0.7})
            for patch in box["boxes"]:
                patch.set_facecolor(matplotlib.colors.to_rgba(colour, MEASURE_ALPHA[m]) if MEASURE_ALPHA[m]
                                    else "white")
            for k, v in enumerate(values):
                ax.text(positions[k], SLOPE_CLIP[1] + 0.08 + (0.2 if j % 2 else 0.0), "%.2f" % np.median(v),
                        ha="center", va="bottom", fontsize=6, color="#333333")
        for k, (lo, hi) in enumerate(pairs):
            bound = log_bound(lo, hi)
            ax.plot([k - 0.4, k + 0.4], [bound, bound], **logarithmic)
            ax.text(k, SLOPE_CLIP[0] - 0.08, "%d" % (s["low"] == lo).sum(), ha="center", va="top", fontsize=7,
                    color="#555555")
        ax.axhline(0.0, color="#999999", linewidth=0.6)
        ax.axhline(1.0, **linear)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([r"%s$\to$%s" % (c.breakpoint_power(lo), c.breakpoint_power(hi)) for lo, hi in pairs])
        ax.set_xlabel("breakpoints")
        ax.set_title("%s %s" % (title, c.label(arm)))
    axes[0].set_ylim(SLOPE_CLIP[0] - 0.35, SLOPE_CLIP[1] + 0.55)
    axes[0].set_yticks([-0.5, 0, 0.5, 1, 1.5])
    axes[0].set_ylabel("slope of the time per iteration")
    handles = [matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba("#555555", MEASURE_ALPHA[m])
                                        if MEASURE_ALPHA[m] else "white", edgecolor="#555555", linewidth=0.7,
                                        label=MEASURE_LABELS[m]) for m in MEASURES]
    handles += [matplotlib.lines.Line2D([], [], label="linear", **linear),
                matplotlib.lines.Line2D([], [], label="logarithmic", **logarithmic)]
    fig.legend(handles=handles, loc="outside upper center", ncol=5)
    c.save(fig, name)


def share_figure(shares, name):
    fig, axes = plt.subplots(1, 2, figsize=(c.TEXT_WIDTH, 2.5), layout="constrained", sharey=True)
    for ax, arm, title in zip(axes, c.MAIN_ARMS, ("(a)", "(b)")):
        part = shares[shares["arm"] == arm].set_index("breakpoints").reindex(list(c.BREAKPOINTS))
        x = np.arange(len(c.BREAKPOINTS))
        bottom = np.zeros(len(x))
        base = np.array(matplotlib.colors.to_rgb(c.color(arm)))
        for j, p in enumerate(PARTS):
            # one hue per solver, from dark (iterations) to light (setup)
            shade = base + (1 - base) * (j / len(PARTS))
            ax.bar(x, part[p], bottom=bottom, width=0.7, color=shade, edgecolor="white", linewidth=1.0,
                   label=p)
            for k in range(len(x)):
                if part[p].iloc[k] >= 0.08:
                    ax.text(x[k], bottom[k] + part[p].iloc[k] / 2, "%.0f" % (100 * part[p].iloc[k]),
                            ha="center", va="center", fontsize=6, color="white" if j < 2 else "#222222")
            bottom += part[p].fillna(0).to_numpy()
        for k in range(len(x)):
            ax.text(x[k], 1.02, "%d" % part["runs"].iloc[k], ha="center", va="bottom", fontsize=6, color="#555555")
        ax.set_xticks(x)
        ax.set_xticklabels([c.breakpoint_power(b) for b in c.BREAKPOINTS])
        ax.set_xlabel("breakpoints")
        ax.set_title("%s %s" % (title, c.label(arm)), pad=10)
    grey = np.array(matplotlib.colors.to_rgb("#555555"))
    handles = [matplotlib.patches.Patch(facecolor=grey + (1 - grey) * (j / len(PARTS)), label=p)
               for j, p in enumerate(PARTS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(PARTS))
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("mean share of the run time (%s)" % c.pct())
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_yticklabels(["0", "25", "50", "75", "100"])
    c.save(fig, name)


# linestyle per measure in time_split_growth (b); colour is the arm
MEASURE_STYLE = {"total": "-", "without_setup": "--", "iterations": ":"}


def growth_figure(frame, table, name):
    fig, axes = plt.subplots(1, 2, figsize=(c.TEXT_WIDTH, 2.8), layout="constrained")
    kappa = np.array(c.BREAKPOINTS, dtype=float)

    ax = axes[0]
    counts = frame.groupby("instance")["breakpoints"].nunique()
    keys = c.test_keys()
    complete = keys.groupby("instance")["breakpoints"].nunique()
    complete = set(complete[complete == len(c.BREAKPOINTS)].index)
    part = frame[frame["instance"].isin(complete) & frame["iterations_tpi"].notna()]
    both = part.groupby(["instance", "breakpoints"])["arm"].transform("nunique") == len(c.MAIN_ARMS)
    part = part[both]
    for arm in c.MAIN_ARMS:
        values = 1e3 * part.loc[part["arm"] == arm].set_index("breakpoints")["iterations_tpi"]
        grouped = values.groupby(level=0)
        q25, q50, q75 = (grouped.quantile(q).reindex(c.BREAKPOINTS) for q in (0.25, 0.5, 0.75))
        ax.fill_between(kappa, q25, q75, color=c.color(arm), alpha=0.18, linewidth=0)
        ax.plot(kappa, q50, **c.line_style(arm))
    ax.set_yscale("log")
    ax.set_ylabel("time per primal iteration [ms]")
    ax.set_title("(a) iterations only, %d instances" % part["instance"].nunique())
    c.breakpoint_axis(ax)
    runs_a = len(part) // len(c.MAIN_ARMS)

    ax = axes[1]
    wide = table.unstack("breakpoints").dropna()
    linear = {"color": "#999999", "linewidth": 0.8, "linestyle": "--"}
    logarithmic = {"color": "#333333", "linewidth": 0.9, "linestyle": (0, (1, 1))}
    ax.plot(kappa, kappa / kappa[0], **linear)
    ax.plot(kappa, np.log(kappa) / np.log(kappa[0]), **logarithmic)
    growth = {}
    for arm in c.MAIN_ARMS:
        for m in MEASURES:
            values = wide[(m, arm)]
            g = values.div(values[c.BREAKPOINTS[0]], axis=0)
            growth[(arm, m)] = [g[b].median() for b in c.BREAKPOINTS]
            ax.plot(kappa, growth[(arm, m)], color=c.color(arm), linestyle=MEASURE_STYLE[m], linewidth=1.3,
                    marker=c.marker(arm), markersize=3, markerfacecolor="white" if m != "total" else c.color(arm))
    ax.set_yscale("log")
    ax.set_ylabel(r"time per iteration / at $10^{1}$")
    ax.set_title("(b) median growth, %d instances" % len(wide))
    c.breakpoint_axis(ax)
    handles = [matplotlib.lines.Line2D([], [], color=c.color(arm), marker=c.marker(arm), linewidth=1.3,
                                       markersize=3, label=c.label(arm)) for arm in c.MAIN_ARMS]
    handles += [matplotlib.lines.Line2D([], [], color="#555555", linestyle=MEASURE_STYLE[m], linewidth=1.1,
                                        label=MEASURE_LABELS[m]) for m in MEASURES]
    handles += [matplotlib.lines.Line2D([], [], label="linear", **linear),
                matplotlib.lines.Line2D([], [], label="logarithmic", **logarithmic)]
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    c.save(fig, name)
    print("%s: (a) %d instances, %d runs per arm; (b) %d instances" % (name, part["instance"].nunique(), runs_a,
                                                                     len(wide)))
    for arm in c.MAIN_ARMS:
        values = 1e3 * part.loc[part["arm"] == arm].set_index("breakpoints")["iterations_tpi"]
        print("  %s median ms per primal iteration: %s" % (c.label_plain(arm), ", ".join(
            "%.3f" % values.groupby(level=0).median()[b] for b in c.BREAKPOINTS)))
        for m in MEASURES:
            print("  %s %s growth: %s" % (c.label_plain(arm), MEASURE_LABELS[m],
                                          ", ".join("%.2f" % v for v in growth[(arm, m)])))


def evaluate(frame, min_runtime, suffix, slopes_only=False):
    table = pair_table(frame, min_runtime)
    s = slopes(table)
    out = slope_table(s)
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    name = c.out_name("time_split_slopes" + suffix)
    out.to_csv(os.path.join(c.TABLE_DIR, name + ".csv"), index=False, float_format="%.4f")
    print("wrote tables/%s.csv" % name)
    slope_figure(s, "time_split_slopes" + suffix)
    if not slopes_only:
        shares = share_table(frame, min_runtime)
        shares.to_csv(os.path.join(c.TABLE_DIR, "time_split_shares%s.csv" % suffix), index=False,
                      float_format="%.4f")
        print("wrote tables/time_split_shares%s.csv" % suffix)
        share_figure(shares, "time_split_shares" + suffix)
    if not suffix and not slopes_only:
        # on the runs of at least 1 s almost no instance qualifies at all four counts
        growth_figure(frame, table, "time_split_growth")
    for arm in c.MAIN_ARMS:
        print("%s, median slope (q25, q75) per decade, runs of at least %g s:" % (c.label_plain(arm), min_runtime))
        for _, row in out.iterrows():
            print("  %5d -> %5d (%3d instances, log bound %.2f): " % (row["low"], row["high"], row["instances"],
                                                                      row["log_bound"])
                  + ", ".join("%s %.2f (%.2f, %.2f)" % (MEASURE_LABELS[m], row["%s_%s_q50" % (arm, m)],
                                                         row["%s_%s_q25" % (arm, m)], row["%s_%s_q75" % (arm, m)])
                              for m in MEASURES))
    if slopes_only:
        return
    print(shares.assign(arm=shares["arm"].map(c.label_plain)).to_string(index=False, float_format="%.3f"))


def main():
    c.setup_style()
    frame = load()
    if c.SUBSET:
        # on a subset only the slope figure of the chapter
        print("subset %s: %d instances in %s" % (c.SUBSET, frame["instance"].nunique(), RESULTS))
        evaluate(frame, MIN_RUNTIME, "", slopes_only=True)
        evaluate(frame, 0.0, ALL_SUFFIX, slopes_only=True)
        return
    evaluate(frame, MIN_RUNTIME, "")
    evaluate(frame, c.MIN_SLOW_TIME, c.HARD_SUFFIX)
    evaluate(frame, 0.0, ALL_SUFFIX, slopes_only=True)
    out = threshold_table(frame)
    out.to_csv(os.path.join(c.TABLE_DIR, "time_split_slopes_thresholds.csv"), index=False, float_format="%.4f")
    print("wrote tables/time_split_slopes_thresholds.csv")
    columns = ["min_runtime", "low", "high", "instances"] + ["%s_%s_q50" % (arm, m) for arm in c.MAIN_ARMS
                                                            for m in MEASURES]
    print(out[columns].rename(columns=lambda k: k.replace(c.MAIN_TRI, "TRI").replace(c.LAM, "LAM"))
          .to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
