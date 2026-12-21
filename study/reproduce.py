"""Recompute the tables, figures and run sets of the computational chapter
from the per-run results in hpc_solve/.

Usage (from this folder):  python reproduce.py [--no-usetex]

--no-usetex draws the figures without LaTeX (the fonts then differ from the
paper; the numbers do not). Outputs: hpc_solve/plots/tables/,
hpc_solve/plots/figures/, hpc_solve/plots/run_sets/; numbers that appear
only in the text are printed by numbers_noscale.py and eval_hull_rerun.py.
See README.md for the files that the paper uses.
"""

import os
import subprocess
import sys

PLOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hpc_solve", "plots")
STEPS = (
    # derived result files: the stall arms completed with the TRI runs on
    # which they follow the same path, and the chain times per run
    ["eval_variants.py"],
    ["eval_hull_rerun.py"],
    # all tables and figures, the run sets
    ["make_all.py"],
    # statistics of the test set (Table 6.1) and the instance list (App. A.5)
    ["instance_stats.py"],
    ["instance_list.py"],
    # numbers of the text and the runtime decomposition (Table 6.4): growth
    # on the complete instances, unsolved runs,
    # lambda ablation, breakpoint file read time
    ["numbers_noscale.py"],
)


def main():
    extra = [arg for arg in sys.argv[1:] if arg == "--no-usetex"]
    env = dict(os.environ, PLOTS_DATA="noscale")
    if extra:
        env["PLOTS_USETEX"] = "0"
    for folder in ("tables", "figures"):
        os.makedirs(os.path.join(PLOTS, folder), exist_ok=True)
    for step in STEPS:
        args = step + (extra if step[0] == "make_all.py" else [])
        print("==== python %s" % " ".join(args), flush=True)
        subprocess.run([sys.executable] + args, cwd=PLOTS, env=env, check=True)


if __name__ == "__main__":
    main()
