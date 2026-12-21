"""Numbers for the text of chapter 7 (PLOTS_DATA=noscale) that no other
script prints: the failure counts of Sec. 7.1 and the factors with failures
counted at the time limit, growth of the shifted geometric
mean from 10 to 10,000 and from 1,000 to 10,000 breakpoints on the complete
instances and on those of the runtime decomposition (with the setup), the unsolved
runs of TRI and lambda with the lambda ablation (results_ns_ablation.csv) and
the standard solvers on them, lambda / H13-primal, and the breakpoint file read
time. It also writes the table of the runtime decomposition,
tables/decomposition_chapter.tex (log_pricing, Sec. 6.4; added 14 December 2026).
Usage: python numbers_noscale.py
"""

import os

import numpy as np
import pandas as pd

import common as c

ABLATION = "results_ns_ablation.csv"
ABL_ARMS = {"without_presolve_default": "presolve", "without_devex_default": "Devex",
            "without_all_default": "options of H13-primal"}


def decomposition_parts():
    """Parts of the runtime on the instances of the runtime decomposition, used by
    decomposition_growth() and decomposition_table(). Growth from 10 to 10,000 breakpoints on the instances of the runtime
    decomposition (common.allbp_instances()), as
    in the text of Sec. 7.4: shifted geometric means (shift 1 s) of the
    runtime (floored at TIME_FLOOR), of the time of the primal iterations
    (iterate_time), of the runtime without setup and of rebuild plus dual
    cleanup, the latter two as shares (iterate + rebuild + cleanup and
    rebuild + cleanup over run_time_exact) of the runtime, the runtime without
    setup floored at TIME_FLOOR; geometric mean of the primal iterations."""
    raw = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[c.TRI][0]), dtype={"model_status": str})
    raw = raw[raw["arm"].isin(c.MAIN_ARMS) & raw["instance"].isin(c.allbp_instances())]
    raw = raw.sort_values("time").drop_duplicates(["instance", "breakpoints", "arm"], keep="last")
    # the chain time of TRI is inside run_time_exact and so in the setup (hull rerun,
    # common.HULL_IN_RUNTIME); add_hull adds nothing there and only fills hull_sec
    raw = c.add_hull(raw, ("runtime", "run_time_exact"))
    runtime = raw["runtime"].clip(lower=c.TIME_FLOOR)
    exact = raw["run_time_exact"].where(raw["run_time_exact"] > 0)
    parts = {
        "runtime": runtime,
        "primal iterations (time)": raw["iterate_time"],
        "without setup": (runtime * (raw["iterate_time"] + raw["rebuild_time"] + raw["cleanup_time"]) / exact)
        .fillna(0).clip(lower=c.TIME_FLOOR),
        "rebuild + cleanup": (runtime * (raw["rebuild_time"] + raw["cleanup_time"]) / exact).fillna(0),
        "rebuild": (runtime * raw["rebuild_time"] / exact).fillna(0),
        "cleanup": (runtime * raw["cleanup_time"] / exact).fillna(0),
    }
    # setup: run_time_exact minus iterations, rebuilds and dual cleanup, as in
    # plot_time_split.py (item 3g, Sec. 7.4: growth 1,000 -> 10,000 and its size
    # at 10,000 breakpoints)
    parts["setup"] = (raw["run_time_exact"] - raw["iterate_time"] - raw["rebuild_time"]
                      - raw["cleanup_time"]).clip(lower=0)
    primal = (raw["pr_ph1"] + raw["pr_ph2"]).clip(lower=1)
    return raw, parts, primal


def decomposition_growth():
    """Print the growth of the parts of decomposition_parts()."""
    raw, parts, primal = decomposition_parts()
    print("decomposition instances:", raw["instance"].nunique())
    for low in (10, 1000):
        for arm in c.MAIN_ARMS:
            m = raw["arm"] == arm
            out = {}
            for name, values in parts.items():
                v = {b: c.sgm(values[m & (raw["breakpoints"] == b)], c.TIME_SHIFT) for b in (low, 10000)}
                out[name] = "%.3f -> %.3f (x%.2f)" % (v[low], v[10000], v[10000] / v[low])
            g = {b: float(np.exp(np.log(primal[m & (raw["breakpoints"] == b)]).mean())) for b in (low, 10000)}
            out["primal iterations (count)"] = "x%.2f" % (g[10000] / g[low])
            print("  %s growth %d -> 10000: %s" % (c.label_short(arm), low, out))



DECOMP_ROWS = [("runtime", "runtime"), ("primal iterations (time)", "primal iterations"),
               ("rebuild", "rebuilds"), ("cleanup", "dual cleanup"), ("setup", "setup"),
               ("without setup", "runtime without setup")]


def decomposition_table():
    """Table of the runtime decomposition (log_pricing, Sec. 6.4): shifted geometric
    means (shift 1 s) of the parts of decomposition_parts() for TRI and lambda at
    every number of breakpoints, the geometric mean of the primal iterations, and
    the factor from 10 to 10,000 breakpoints, left out where the value at 10
    breakpoints rounds to 0.000. Shifted geometric means of the parts do not add up
    to that of the runtime. Also prints, for the text, the number of runs with a dual
    cleanup and the mean share of the setup in the runtime at 10,000 breakpoints."""
    raw, parts, primal = decomposition_parts()
    n = raw["instance"].nunique()
    bps = list(c.BREAKPOINTS)
    head = " & ".join("{:,}".format(b).replace(",", "{,}") for b in bps)
    lines = [r"\begin{tabular}{ll" + "r" * len(bps) + "r}", r"\toprule",
             r" & & \multicolumn{%d}{c}{breakpoints} & \\" % len(bps),
             r"\cmidrule(lr){3-%d}" % (2 + len(bps)),
             r"solver & part & " + head + r" & factor \\", r"\midrule"]
    for k, arm in enumerate(c.MAIN_ARMS):
        m = raw["arm"] == arm
        rows = []
        for key, label in DECOMP_ROWS:
            v = [c.sgm(parts[key][m & (raw["breakpoints"] == b)], c.TIME_SHIFT) for b in bps]
            rows.append((label + r" [s]", ["%.3f" % x for x in v], v[-1] / v[0] if v[0] >= 0.0005 else None))
        g = [float(np.exp(np.log(primal[m & (raw["breakpoints"] == b)]).mean())) for b in bps]
        rows.insert(2, ("primal iterations [count]", ["{:,.0f}".format(x).replace(",", "{,}") for x in g], g[-1] / g[0]))
        for r, (label, vals, fac) in enumerate(rows):
            name = (r"\multirow{%d}{*}{%s}" % (len(rows), c.ARMS[arm][1])) if r == 0 else ""
            lines.append("%s & %s & %s & %s \\\\" % (name, label, " & ".join(vals), "--" if fac is None else "%.1f" % fac))
        if k < len(c.MAIN_ARMS) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    with open(os.path.join(c.TABLE_DIR, "decomposition_chapter.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for arm in c.MAIN_ARMS:
        m = (raw["arm"] == arm) & (raw["breakpoints"] == bps[-1])
        share = (parts["setup"] / raw["run_time_exact"])[m]
        print("  %s at %d: dual cleanup on %d of %d runs, mean setup share %.3f, above one half on %d" % (
            c.label_short(arm), bps[-1], (raw["cleanup_time"][m] > 0).sum(), m.sum(), share.mean(), (share > 0.5).sum()))
    print("decomposition table: %d instances, written to %s" % (n, os.path.join(c.TABLE_DIR, "decomposition_chapter.tex")))

def failure_numbers(tp, cls):
    """Failures of Sec. 7.1: runs on which at least one of the five solvers
    fails, of them the runs no HiGHS-based solver can read, the failures per
    solver on the remaining runs, the runs on which TRI fails but none of
    lambda, H13 and H13-primal, and the factors lambda / TRI and GRB / TRI
    with failures counted at the time limit on all runs and on the runs
    HiGHS can read."""
    b = tp.index.get_level_values("breakpoints")
    failed = cls == c.FAILED
    unreadable = tp.index.isin(list(c.UNREADABLE))
    any_fail = failed.any(axis=1).to_numpy()
    rest = any_fail & ~unreadable
    print("failures: at least one solver fails on %d runs, %d of them unreadable for HiGHS, %d others"
          % (any_fail.sum(), (any_fail & unreadable).sum(), rest.sum()))
    print("  failures per solver on the %d others:" % rest.sum(),
          {c.label_short(a): int(failed.loc[rest, a].sum()) for a in c.CHAPTER_ARMS})
    others = [c.LAM, "default_clean", "primal_default_clean"]
    only_tri = rest & failed[c.TRI].to_numpy() & ~failed[others].any(axis=1).to_numpy()
    print("  TRI fails, none of lambda, H13, H13-primal: %d" % only_tri.sum())
    for name, sel in (("all runs", np.ones(len(tp), dtype=bool)), ("runs HiGHS can read", ~unreadable)):
        out = {}
        for a in (c.LAM, "gurobi"):
            out[c.label_short(a) + "/TRI"] = {
                bp: round(c.sgm(tp.loc[sel & (b == bp), a], c.TIME_SHIFT)
                          / c.sgm(tp.loc[sel & (b == bp), c.TRI], c.TIME_SHIFT), 2) for bp in (1000, 10000)}
        print("  failures at the time limit, %s:" % name, out)


def main():
    decomposition_growth()
    decomposition_table()
    arms = c.CHAPTER_ARMS
    data = c.load(arms=arms, verbose=False)
    failure_numbers(c.wide(data, "time_par"), c.wide(data, "cls"))
    tp = c.wide(data, "time_par")
    cls = c.wide(data, "cls")
    st = c.wide(data, "status")
    b = tp.index.get_level_values("breakpoints")
    inst = tp.index.get_level_values("instance")

    # growth on the complete instances of the chapter (common.complete_instances(),
    # Table 7.3; Sec. 7.3: 10 -> 10,000 and 1,000 -> 10,000)
    complete = set(c.complete_instances())
    m = np.isin(inst, list(complete))
    print("complete instances:", len(complete))
    sg = {arm: {bp: c.sgm(tp.loc[m & (b == bp), arm], c.TIME_SHIFT) for bp in c.BREAKPOINTS} for arm in arms}
    for arm in arms:
        print("  %-12s sgm %s growth 10->10000 %.1f, 1000->10000 %.2f"
              % (c.label_short(arm), {k: round(v, 3) for k, v in sg[arm].items()},
                 sg[arm][10000] / sg[arm][10], sg[arm][10000] / sg[arm][1000]))
    print("  lambda/TRI on complete instances:", {bp: round(sg[c.LAM][bp] / sg[c.TRI][bp], 2) for bp in c.BREAKPOINTS})

    # lambda / H13-primal on all runs per breakpoint count
    print("lambda / H13-primal (all runs):",
          {bp: round(c.sgm(tp.loc[b == bp, c.LAM], 1) / c.sgm(tp.loc[b == bp, "primal_default_clean"], 1), 2)
           for bp in c.BREAKPOINTS})
    print("GRB, H13-primal / TRI at 10000:",
          {a: round(c.sgm(tp.loc[b == 10000, a], 1) / c.sgm(tp.loc[b == 10000, c.TRI], 1), 2)
           for a in ("gurobi", "primal_default_clean", "default_clean")})

    # unsolved readable runs
    readable = ~pd.MultiIndex.from_arrays([inst, b]).isin(list(c.UNREADABLE))
    un_t = readable & (cls[c.TRI] != c.SOLVED).to_numpy()
    un_l = readable & (cls[c.LAM] != c.SOLVED).to_numpy()
    both = un_t & un_l
    print("unsolved readable: TRI %d, lambda %d, both %d, union %d" % (un_t.sum(), un_l.sum(), both.sum(),
                                                                         (un_t | un_l).sum()))
    for name, sel in (("TRI", un_t), ("lambda", un_l), ("both", both)):
        print("  status %s:" % name, st.loc[sel, c.TRI if name != "lambda" else c.LAM].value_counts().to_dict())
        print("    solved by:", {c.label_short(a): int((cls.loc[sel, a] == c.SOLVED).sum())
                                 for a in ("default_clean", "primal_default_clean", "gurobi")})
    # ablation
    ab = pd.read_csv(os.path.join(c.DATA_DIR, ABLATION), dtype={"model_status": str})
    ab = ab.sort_values("time").drop_duplicates(["instance", "breakpoints", "arm"], keep="last")
    ab["solved"] = ab["model_status"].map(c.classify).fillna(c.FAILED).eq(c.SOLVED)
    # contradicting status counts as unsolved for the ablation arms too
    ab.loc[[k in c.STATUS_CONFLICT_RUNS for k in zip(ab["instance"], ab["breakpoints"])], "solved"] = False
    keys = {name: set(zip(inst[sel], b[sel])) for name, sel in (("TRI", un_t), ("lambda", un_l), ("both", both))}
    h13p = set(zip(inst[(cls["primal_default_clean"] == c.SOLVED).to_numpy()],
                   b[(cls["primal_default_clean"] == c.SOLVED).to_numpy()]))
    print("ablation rows:", len(ab), ab.groupby("arm").size().to_dict())
    for name, k in keys.items():
        out = {}
        for arm, lab in ABL_ARMS.items():
            a = ab[ab["arm"] == arm]
            s = set(zip(a.loc[a["solved"], "instance"], a.loc[a["solved"], "breakpoints"]))
            out[lab] = len(s & k)
            if arm == "without_all_default":
                out["of them also H13-primal"] = len(s & k & h13p)
                out["H13-primal"] = len(k & h13p)
        print("  ablation on unsolved %s (%d):" % (name, len(k)), out)

    # breakpoint file read time and solve time of TRI at 10000
    raw = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[c.TRI][0]))
    raw = raw[(raw["arm"] == c.TRI) & (raw["breakpoints"] == 10000)]
    raw = raw.sort_values("time").drop_duplicates(["instance", "breakpoints"], keep="last")
    raw = c.add_hull(raw)
    print("TRI at 10000: median bp read time %.2f s, median runtime %.2f s with hull time (median %.3f s) (n=%d)"
          % (raw["bp_read_time"].median(), raw["runtime"].median(), raw["hull_sec"].median(), len(raw)))
    ok = raw["model_status"].isin(["Optimal", "Infeasible"])
    print("  on solved runs: median runtime %.2f s, bp read %.2f s" % (raw.loc[ok, "runtime"].median(),
                                                                     raw.loc[ok, "bp_read_time"].median()))
    print("TRI stall switch fired on %d runs" % int((pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[c.TRI][0]))
                                                       .query("arm == @c.TRI")["stall_switches"] > 0).sum()))


if __name__ == "__main__":
    main()
