"""Tables of the appendix that back numbers of chapter 7.
Usage: python make_appendix.py

Writes to TABLE_DIR:
- appendix_variants.tex: variant arms on the runs without failures (subset
  NOFAIL, as Remark 7.1). Ratio of the shifted geometric means arm / TRI
  (eval_variants.ratio: all runs of the breakpoint count, unsolved at the time
  limit), geometric mean of the iteration ratio on the runs both arms solve,
  and the runs on which the stall switch fires. Needs the file of the stall
  arms that eval_variants.py writes.
- appendix_objective.tex: objective values against GRB on all runs, as the
  paragraph on solution quality in Section 7.1: runs that both solve to
  optimality, deviations |obj - obj_GRB| / max(1, |obj_GRB|) above 1e-6 and
  1e-4, largest deviation.
- appendix_blocks.tex: shape of the nonlinearities per breakpoint count, from
  chains_summary_noscale.txt (chains.awk and chains_eval.py on the
  breakpoint files of the study), in hpc_solve_fix/stats/chains/ of the
  repository or chains/ of the study folder of the archive.
The table for failures counted at the time limit is summary_chapter.tex from
make_tables.py.
"""

import os
import re

import numpy as np
import pandas as pd

import common as c
from eval_variants import ratio

CHAINS_DIRS = (  # repository layout, archive layout (study/chains)
    os.path.join(c.DATA_DIR, "..", "hpc_solve_fix", "stats", "chains"),
    os.path.join(c.DATA_DIR, "..", "chains"),
)
CHAINS = next((os.path.join(d, "chains_summary_noscale.txt") for d in CHAINS_DIRS
               if os.path.isfile(os.path.join(d, "chains_summary_noscale.txt"))),
              os.path.join(CHAINS_DIRS[0], "chains_summary_noscale.txt"))
LAM_S = "without_noperturb_stall"
VARIANT_ROWS = (  # arm, reference for the iterations (None: no iteration row), label
    (c.TRIP, c.TRI, r"TRI with perturbation from the start"),
    ("with_noperturb_stall5000", None, r"TRI, stall switch after $5{,}000$ iterations"),
    ("with_noperturb_stall50000", None, r"TRI, stall switch after $50{,}000$ iterations"),
    (LAM_S, c.LAM, r"$\armlam$ with the perturbation policy of TRI"),
    (c.LAM, None, r"$\armlam$"),
)


def fmt_bp(b):
    return "{:,}".format(b).replace(",", "{,}")


def header(first):
    return [r"\begin{tabular}{l" + "r" * len(c.BREAKPOINTS) + "}", r"\toprule",
            first + " & " + " & ".join(fmt_bp(b) for b in c.BREAKPOINTS) + r" \\", r"\midrule"]


def variants():
    c.set_subset("nofail")
    arms = (c.TRI,) + tuple(a for a, _, _ in VARIANT_ROWS)
    data = c.load(arms=arms, verbose=False)
    time_par = c.wide(data, "time_par")
    solved = c.wide(data, "cls") == c.SOLVED
    iters = c.wide(data, "iterations")
    level = time_par.index.get_level_values("breakpoints")
    lines = header("breakpoints")
    lines.append(r"\multicolumn{%d}{l}{\emph{runtime relative to TRI}} \\" % (len(c.BREAKPOINTS) + 1))
    for arm, _, label in VARIANT_ROWS:
        cells = ["%.2f" % ratio(time_par, solved, arm, c.TRI, level == b)[0] for b in c.BREAKPOINTS]
        lines.append(r"\quad %s & %s \\" % (label, " & ".join(cells)))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{%d}{l}{\emph{iterations relative to the same solver as in \Cref{tab:summary}}} \\"
                 % (len(c.BREAKPOINTS) + 1))
    for arm, ref, label in VARIANT_ROWS:
        if ref is None:
            continue
        cells = []
        for b in c.BREAKPOINTS:
            m = (level == b) & solved[arm] & solved[ref] & (iters[arm] > 0) & (iters[ref] > 0)
            cells.append("%.2f" % float(np.exp(np.log(iters.loc[m, arm] / iters.loc[m, ref]).mean())))
        lines.append(r"\quad %s & %s \\" % (label, " & ".join(cells)))
    # runs on which the stall switch fires, among the runs without failures
    nofail = c.nofail_runs()
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{%d}{l}{\emph{runs on which the stall switch fires}} \\" % (len(c.BREAKPOINTS) + 1))
    for arm, label in ((c.TRI, "TRI"), (LAM_S, r"$\armlam$ with the perturbation policy of TRI")):
        raw = pd.read_csv(os.path.join(c.DATA_DIR, c.ARMS[arm][0]), dtype={"model_status": str})
        raw = raw[raw["arm"] == arm].sort_values("time").drop_duplicates(["instance", "breakpoints"], keep="last")
        raw = raw[[k in nofail for k in zip(raw["instance"], raw["breakpoints"])]]
        fired = raw[pd.to_numeric(raw["stall_switches"], errors="coerce") > 0]
        cells = ["%d" % (fired["breakpoints"] == b).sum() for b in c.BREAKPOINTS]
        lines.append(r"\quad %s & %s \\" % (label, " & ".join(cells)))
    lines += [r"\midrule", r"runs & " + " & ".join(
        "%d" % len(time_par[level == b]) for b in c.BREAKPOINTS) + r" \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def objective():
    c.set_subset("")
    arms = (c.TRI, c.LAM, "default_clean", "primal_default_clean", "gurobi")
    data = c.load(arms=arms, verbose=False)
    status = c.wide(data, "status")
    obj = c.wide(data, "objective")
    ref = obj["gurobi"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"solver & both optimal & $> 10^{-6}$ & $> 10^{-4}$ & largest \\", r"\midrule"]
    for arm in arms[:-1]:
        both = (status[arm] == "Optimal") & (status["gurobi"] == "Optimal")
        dev = ((obj[arm] - ref).abs() / np.maximum(1.0, ref.abs()))[both]
        lines.append(r"%s & %d & %d & %d & %s \\" % (
            c.ARMS[arm][1].replace(r"$\lambda$", r"$\armlam$"), both.sum(), (dev > 1e-6).sum(),
            (dev > 1e-4).sum(), number(dev.max())))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def number(x):
    """Two significant digits, powers of ten in LaTeX."""
    text = "%.2g" % x
    if "e" not in text:
        return text
    mant, exp = text.split("e")
    return r"$%s \cdot 10^{%d}$" % (mant, int(exp))


def blocks():
    rows = {}
    with open(CHAINS, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"^(convex %|concave %|mixed %|linear %|kmax = N %|blocks)\s+([0-9.][0-9.\s]*)$", line.strip())
            if m:
                rows[m.group(1)] = [float(v) for v in m.group(2).split()]
    lines = header("breakpoints")
    lines.append(r"nonlinearities & %s \\" % " & ".join("{:,}".format(int(v)).replace(",", "{,}")
                                                         for v in rows["blocks"]))
    lines.append(r"\midrule")
    for key, label in (("convex %", r"convex [\%]"), ("concave %", r"concave [\%]")):
        lines.append(r"%s & %s \\" % (label, " & ".join("%.1f" % v for v in rows[key])))
    other = [a + b for a, b in zip(rows["mixed %"], rows["linear %"])]
    lines.append(r"neither [\%%] & %s \\" % " & ".join("%.1f" % v for v in other))
    lines.append(r"all breakpoints extreme [\%%] & %s \\" % " & ".join("%.1f" % v for v in rows["kmax = N %"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(c.TABLE_DIR, exist_ok=True)
    for name, make in (("appendix_variants", variants), ("appendix_objective", objective),
                       ("appendix_blocks", blocks)):
        text = make()
        with open(os.path.join(c.TABLE_DIR, name + ".tex"), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("wrote tables/%s.tex" % name)
        print(text)
    c.set_subset("")


if __name__ == "__main__":
    main()
