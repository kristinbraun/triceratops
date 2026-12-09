"""How fast the time per iteration grows with the breakpoints.

For a run, the time per iteration is its runtime over its number of
iterations. Between two breakpoint counts kappa < kappa' of one instance its
growth is measured by the slope in log-log scale,

    s = log(t(kappa') / t(kappa)) / log(kappa' / kappa),

so that s = 1 means growth proportional to the breakpoints and s = 0 no
growth. The breakpoint counts are a decade apart, so s is the growth in
decades per decade. If the time per iteration were a + b log(kappa) with
a, b >= 0, as Section 5 predicts for TRICERATOPS, then s could not exceed the
slope of log(kappa) itself, log10(log(kappa') / log(kappa)); the figure
draws that bound.

Runs: every run on which both arms report iterations and a runtime, whatever
the final status, as in scaling_main (b). Runtimes near the
resolution of 0.01 s make the time per iteration unreliable, so a pair of
breakpoint counts of an instance is used only if both arms need at least
MIN_RUNTIME at both counts. This is a statement about the mechanism, not a
comparison of results, so the restriction does not favour an arm.

Writes figures/slopes_time_per_iteration and tables/slopes.csv for the
main arms.

(a) distribution of s per pair of consecutive breakpoint counts, both arms
    on the same instances; reference lines s = 0, s = 1 and the bound of a
    logarithmic growth.
(b) median growth t(kappa) / t(10) on the instances that qualify at all
    four breakpoint counts, with the references kappa / 10 and
    log(kappa) / log(10).
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

MIN_RUNTIME = 0.1


def time_per_iteration(data, arms=c.MAIN_ARMS, solved_only=False):
    ok = (data["iterations"] > 0) & data["runtime"].notna() & (data["runtime"] >= MIN_RUNTIME)
    if solved_only:
        ok &= data["cls"] == c.SOLVED
    part = data[ok & data["arm"].isin(arms)]
    tpi = part["runtime"] / part["iterations"]
    table = tpi.groupby([part["instance"], part["breakpoints"], part["arm"]]).first().unstack("arm")
    # all arms at the same run
    return table[list(arms)].dropna()


def slopes(table):
    rows = []
    for lo, hi in zip(c.BREAKPOINTS[:-1], c.BREAKPOINTS[1:]):
        a = table.xs(lo, level="breakpoints")
        b = table.xs(hi, level="breakpoints")
        idx = a.index.intersection(b.index)
        s = np.log(b.loc[idx] / a.loc[idx]) / np.log(hi / lo)
        s["low"], s["high"] = lo, hi
        rows.append(s.reset_index())
    return pd.concat(rows, ignore_index=True)


def log_bound(lo, hi):
    return np.log(np.log(hi) / np.log(lo)) / np.log(hi / lo)


# slopes beyond this range are drawn at its edge
SLOPE_CLIP = (-0.5, 1.5)


def figure(table, s, arms=c.MAIN_ARMS, name="slopes_time_per_iteration"):
    fig, axes = plt.subplots(1, 2, figsize=(c.TEXT_WIDTH, 2.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.25, 1]})
    pairs = list(zip(c.BREAKPOINTS[:-1], c.BREAKPOINTS[1:]))
    linear = {"color": "#999999", "linewidth": 0.8, "linestyle": "--"}
    logarithmic = {"color": "#333333", "linewidth": 0.9, "linestyle": (0, (1, 1))}

    ax = axes[0]
    step = 0.72 / len(arms)
    for j, arm in enumerate(arms):
        colour = c.color(arm)
        offset = -0.36 + step * (j + 0.5)
        values = [s.loc[s["low"] == lo, arm].to_numpy() for lo, _ in pairs]
        positions = [k + offset for k in range(len(pairs))]
        box = ax.boxplot([np.clip(v, *SLOPE_CLIP) for v in values], positions=positions, widths=0.8 * step,
                         patch_artist=True, showfliers=True,
                         flierprops={"marker": ".", "markersize": 2, "markeredgecolor": colour},
                         medianprops={"color": "black", "linewidth": 0.9},
                         whiskerprops={"color": colour, "linewidth": 0.7},
                         capprops={"color": colour, "linewidth": 0.7},
                         boxprops={"edgecolor": colour, "linewidth": 0.7})
        for patch in box["boxes"]:
            # open boxes for the arms without the update limit, as the open markers
            patch.set_facecolor("white" if c.open_marker(arm) else matplotlib.colors.to_rgba(colour, 0.3))
        # with more than two arms the medians alternate between two rows
        lift = 0.2 if len(arms) > 2 and j % 2 else 0.0
        for k, v in enumerate(values):
            ax.text(positions[k], SLOPE_CLIP[1] + 0.08 + lift, "%.2f" % np.median(v), ha="center", va="bottom",
                    fontsize=7 if len(arms) <= 2 else 6, color=colour)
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
    ax.set_ylim(SLOPE_CLIP[0] - 0.35, SLOPE_CLIP[1] + (0.35 if len(arms) <= 2 else 0.55))
    ax.set_yticks([-0.5, 0, 0.5, 1, 1.5])
    ax.set_ylabel("slope of the time per iteration")
    ax.set_title("(a) slope per decade of breakpoints")

    ax = axes[1]
    wide = table.unstack("breakpoints").dropna()
    kappa = np.array(c.BREAKPOINTS, dtype=float)
    ax.plot(kappa, kappa / kappa[0], label="linear", **linear)
    ax.plot(kappa, np.log(kappa) / np.log(kappa[0]), label="logarithmic", **logarithmic)
    for arm in arms:
        growth = wide[arm].div(wide[arm][c.BREAKPOINTS[0]], axis=0)
        ax.plot(kappa, [growth[b].median() for b in c.BREAKPOINTS], **c.line_style(arm))
    ax.set_yscale("log")
    ax.set_ylabel(r"time per iteration / at $10^{1}$")
    ax.set_title("(b) median growth, %d instances" % len(wide))
    c.breakpoint_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    if len(arms) <= 2:
        order = [2, 3, 0, 1]
        fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center", ncol=4)
    else:
        # arms in pairs as in common.fig_legend, the references in a third column
        order = [2, 4, 3, 5, 0, 1]
        fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center", ncol=3)
    c.save(fig, name)
    return wide


def evaluate(data, arms, name, solved_only=False):
    table = time_per_iteration(data, arms, solved_only)
    s = slopes(table)
    wide = figure(table, s, arms, name)
    rows = []
    for lo, hi in zip(c.BREAKPOINTS[:-1], c.BREAKPOINTS[1:]):
        part = s[s["low"] == lo]
        row = {"low": lo, "high": hi, "instances": len(part), "log_bound": log_bound(lo, hi)}
        for arm in arms:
            for q in (0.25, 0.5, 0.75):
                row["%s_q%d" % (arm, round(100 * q))] = part[arm].quantile(q)
        rows.append(row)
    out = pd.DataFrame(rows)
    for arm in arms:
        growth = wide[arm].div(wide[arm][c.BREAKPOINTS[0]], axis=0)
        print("%s: median growth of the time per iteration relative to 10 breakpoints on %d instances: %s"
              % (c.label_plain(arm), len(wide), ", ".join("%.2f" % growth[b].median() for b in c.BREAKPOINTS)))
    table_name = "slopes" + name[len("slopes_time_per_iteration"):] if name.startswith("slopes_time") else name
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    out.to_csv(os.path.join(c.TABLE_DIR, table_name + ".csv"), index=False, float_format="%.4f")
    print("wrote tables/%s.csv" % table_name)
    print(out.to_string(index=False))


def main():
    c.setup_style()
    data = c.highs_runs(c.load(arms=c.MAIN_ARMS))
    evaluate(data, c.MAIN_ARMS, "slopes_time_per_iteration")


if __name__ == "__main__":
    main()
