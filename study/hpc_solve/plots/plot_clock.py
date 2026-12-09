"""Where the speedup of TRICERATOPS over lambda-MIP comes from: iterations
and time per iteration, both from the main runs.

Every solve of the study ran after a 3 s load on its core, so that the
clock frequency does not distort the time per iteration of short runs.

Input (one directory up): the CSV of TRI and LAM in common.ARMS (iterations
per phase and the iterate time of the "Primal time split" log line).

Writes figures/clock_mechanism, both panels on the ALLBP instances (see
common.allbp_instances: TRI and LAM solve all four breakpoint counts), the
runs both arms solve; as for the runtime decomposition, iteration counts are
only complete on solved runs:
(a) ratio LAM / TRI of the primal iterations, of Phase I and of Phase II
    (geometric means), per number of breakpoints;
(b) time per primal iteration (iterate time / primal iterations) of TRI and
    LAM: median over the instances, with the interquartile range, and a
    reference line for linear growth.
Prints the plotted values.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

ARMS = (c.MAIN_TRI, c.LAM)


def main_runs():
    """Solved runs of TRI and LAM on the ALLBP instances, one row per run
    (latest timestamp wins), with the primal iterations and the time per
    primal iteration in microseconds."""
    frame = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[c.MAIN_TRI][0]))
    frame = frame[frame["arm"].isin(ARMS) & frame["instance"].isin(c.allbp_instances())
                  & frame["breakpoints"].isin(c.BREAKPOINTS)]
    frame = frame.sort_values("time").drop_duplicates(["instance", "breakpoints", "arm"], keep="last")
    frame = frame[frame["model_status"].map(c.classify) == c.SOLVED].copy()
    frame["primal"] = frame["pr_ph1"] + frame["pr_ph2"]
    frame["tpi"] = np.where(frame["primal"] > 0, 1e6 * frame["iterate_time"] / frame["primal"].clip(lower=1), np.nan)
    return frame


def iteration_ratios(frame):
    wide = frame.pivot_table(index=["instance", "breakpoints"], columns="arm",
                             values=["primal", "pr_ph1", "pr_ph2"], aggfunc="last").dropna()
    out = {}
    for part in ("primal", "pr_ph1", "pr_ph2"):
        num, den = wide[(part, c.LAM)], wide[(part, c.MAIN_TRI)]
        ok = (num > 0) & (den > 0)
        out[part] = np.exp(np.log(num[ok] / den[ok]).groupby(level="breakpoints").mean())
    return pd.DataFrame(out)


def iteration_times(frame):
    """Time per primal iteration per arm: instances x breakpoints, only
    instances with a value for both arms at all four breakpoint counts."""
    wide = frame.pivot_table(index="instance", columns=["arm", "breakpoints"], values="tpi", aggfunc="last")
    wide = wide.dropna()
    return {arm: wide[arm][list(c.BREAKPOINTS)] for arm in ARMS}


def main():
    c.setup_style()
    frame = main_runs()
    ratios = iteration_ratios(frame)
    times = iteration_times(frame)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(c.TEXT_WIDTH, 0.42 * c.TEXT_WIDTH))

    styles = {"primal": ("primal iterations", "-", "s"), "pr_ph1": (r"Phase~I", "--", "o"),
              "pr_ph2": (r"Phase~II", ":", "^")}
    for part, (lab, ls, mk) in styles.items():
        ax1.plot(ratios.index, ratios[part], linestyle=ls, marker=mk, color="#555555", markersize=4)
        # label on the curve instead of a legend, which would cover Phase I
        ax1.text(10 ** 2.5, ratios[part].mean() + 0.07, lab, fontsize=7, ha="center", va="bottom")
    ax1.axhline(1.0, color="#999999", linewidth=0.6)
    c.breakpoint_axis(ax1)
    # room above the highest curve for its label
    ax1.set_ylim(0.8, max(2.6, float(ratios.max().max()) + 0.4))
    ax1.set_ylabel(r"ratio $\lambda$ / TRI")
    ax1.set_title("(a) iterations", fontsize=9)

    for arm in ARMS:
        table = times[arm]
        med, q1, q3 = table.median(), table.quantile(0.25), table.quantile(0.75)
        ax2.plot(med.index, med.values, color=c.color(arm), marker=c.marker(arm), markersize=4, label=c.label(arm))
        ax2.fill_between(med.index, q1.values, q3.values, color=c.color(arm), alpha=0.2, linewidth=0)
    ref = times[c.MAIN_TRI].median()
    grid = np.array(c.BREAKPOINTS, dtype=float)
    ax2.plot(grid, ref[10] * grid / 10.0, color="#999999", linestyle="--", linewidth=0.6, label="linear")
    ax2.set_yscale("log")
    c.breakpoint_axis(ax2)
    ax2.set_ylabel(r"time per primal iteration [$\mu$s]")
    ax2.set_title("(b) time per iteration", fontsize=9)
    ax2.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    c.save(fig, "clock_mechanism")

    print("iteration ratios LAM/TRI (ALLBP, runs both solve):")
    print(ratios.round(2).to_string())
    print("time per primal iteration [us], main runs, %d instances:" % len(times[c.MAIN_TRI]))
    for arm in ARMS:
        t = times[arm]
        print(c.LONG_NAMES.get(arm, arm), "median", t.median().round(1).to_dict(), "q25", t.quantile(0.25).round(1).to_dict(),
              "q75", t.quantile(0.75).round(1).to_dict())
    print("ratio LAM/TRI of the times per instance, median:",
          (times[c.LAM] / times[c.MAIN_TRI]).median().round(2).to_dict())


if __name__ == "__main__":
    main()
