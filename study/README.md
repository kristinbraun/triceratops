# Computational study: results and evaluation

This folder holds the per-run results of the computational study, the
scripts that compute every table, figure and number of Section 6 and
Appendix A from them, and the solver settings of the runs. The folder
`hpc_solve/` keeps its name from the authors' repository, so that the scripts
run unchanged.

| Path | Content |
| --- | --- |
| `hpc_solve/` | per-run results of all solvers (CSV), the test list, statistics of the LPs and the script that computes them |
| `hpc_solve/plots/` | evaluation scripts (Python) |
| `chains/` | shape of the nonlinearities (Table A.1) and the scripts that computed it from the breakpoint files |
| `solvers/` | option files of H13 and H13-primal, the script that ran Gurobi |
| `reproduce.py` | runs the evaluation |

## Recomputing the tables and figures

Requirements: Python 3.10 or later with numpy, pandas and matplotlib 3.7 or
later; for figures in the fonts of the paper, LaTeX with `latex` and
`dvipng` on the PATH. From this folder:

```bash
python reproduce.py               # figures typeset with LaTeX, as in the paper
python reproduce.py --no-usetex   # without LaTeX (other fonts, same content)
```

It takes about ten minutes. The files of the paper:

| Paper | File (in `hpc_solve/plots/`) |
| --- | --- |
| Table 6.1 | `tables/instance_stats_chapter.tex` |
| Table 6.2 | `tables/summary_chapter_nofail.tex` |
| Table 6.3 | `tables/summary_chapter_complete.tex` |
| Figure 6.1 | `figures/speedup_breakpoints_nofail.pdf` |
| Figure 6.2 | `figures/scatter_runtime_main_nofail.pdf` |
| Figure 6.3 | `figures/clock_mechanism.pdf` |
| Table 6.4 | `tables/decomposition_chapter.tex` (written by `numbers_noscale.py`) |
| Table A.1 | `tables/appendix_blocks.tex` |
| Table A.2 | `tables/summary_chapter.tex` |
| Table A.3 | `tables/appendix_variants.tex` |
| Table A.4 | `tables/appendix_objective.tex` |
| Appendix A.5 | `tables/instance_list.tex` |

Numbers that appear only in the text are printed to the console by
`numbers_noscale.py`, `eval_hull_rerun.py`, `eval_variants.py` and
`make_tables.py`. The scripts also write further figures and tables that
the paper does not use.

## Run sets

The run sets of Section 6 are in `hpc_solve/plots/run_sets/`
(`reproduce.py` rewrites them with `write_run_sets.py`):

| File | Content |
| --- | --- |
| `runs_classified.csv` | every run (instance, breakpoints) and each of the five solvers: status as reported, class (solved = Optimal or Infeasible, time limit, failed), objective value, runtime as used in the paper, iterations |
| `unreadable_runs.csv` | the 117 runs that no HiGHS-based solver can read (failures of TRI, lambda-MIP, H13, H13-primal) |
| `status_conflict_runs.csv` | the 3 runs on which the solvers contradict each other on feasibility (failures of all five solvers) |
| `nofail_runs.csv` | the 2,346 runs on which none of the five solvers fails, chosen per breakpoint count (Table 6.2, Figures 6.1, 6.2) |
| `complete_instances.txt` | the 434 instances with all four runs in `nofail_runs.csv` (Table 6.3) |
| `decomposition_instances.txt` | the 433 of them that TRI and lambda-MIP solve at every breakpoint count (Figure 6.3, Table 6.4) |

The rules are those of Section 6.1, implemented in
`hpc_solve/plots/common.py` (`load`, `nofail_runs`, `complete_instances`,
`allbp_instances`, `STATUS_CONFLICT_RUNS`).

## Result files

One row per run and solver (column `arm`); if a run occurs twice, the row
with the later timestamp (`time`) counts. `runtime` is the run time the
solver reports (HiGHS: "HiGHS run time"; Gurobi: `Runtime`), in seconds. It
excludes reading the LP and the breakpoint file and, for the arms with a
breakpoint file, includes computing the chains of the blocks.
`model_status` is empty if the solver ended without one (for instance
because it could not read the LP).

Option files: `tri` and `lambda` are `../examples/options_tri.txt` and
`../examples/options_lambda.txt`, `h13` and `h13_primal` are in `solvers/`.

| Solver in the paper | `arm` | File | Code | Options |
| --- | --- | --- | --- | --- |
| TRI | `with_noperturb_update_default` | `results_hr_tri_lambda.csv` | TRICERATOPS, state A | `tri` + breakpoint file |
| lambda-MIP | `without_update_default` | `results_hr_tri_lambda.csv` | TRICERATOPS, state A | `lambda` |
| H13 | `default_clean` | `results_ns_h13.csv` | HiGHS v1.13.1 | `h13` |
| H13-primal | `primal_default_clean` | `results_ns_h13.csv` | HiGHS v1.13.1 | `h13_primal` |
| GRB | `gurobi` | `results_ns_grb.csv` | Gurobi 13.0.3 | `solvers/solve_gurobi.py`: one thread, time limit 3600 s, otherwise defaults |
| Table A.3: TRI with perturbation from the start | `with_update_default` | `results_hr_variants.csv` | TRICERATOPS, state A | `lambda` + breakpoint file |
| Table A.3: TRI, stall switch after 5,000 / 50,000 iterations | `with_noperturb_stall5000`, `with_noperturb_stall50000` | `results_hr_variants.csv` | TRICERATOPS, state A | `tri` + breakpoint file, `simplex_primal_stall_iterations` 5000 / 50000 |
| Table A.3: lambda-MIP with the perturbation policy of TRI | `without_noperturb` | `results_ns_variants.csv` | TRICERATOPS, state B | `tri` without the line `simplex_primal_stall_iterations` |
| not in the paper: lambda-MIP with the perturbation policy and the stall switch of TRI | `without_noperturb_stall` | `results_ns_variants.csv` | TRICERATOPS, state B | `tri` |
| not in the paper: lambda-MIP with presolve / with Devex / with presolve, Devex and the default price strategy (printed by `numbers_noscale.py`) | `without_presolve_default`, `without_devex_default`, `without_all_default` | `results_ns_ablation.csv` | TRICERATOPS, state B | `lambda` without the line `presolve`, without `simplex_primal_edge_weight_strategy`, or without these two and `simplex_price_strategy` |

`reproduce.py` also writes two derived files: `results_hr_variants_full.csv`
(`eval_variants.py`) completes the stall arms, which were run only where the
stall switch could matter, with the TRI runs on which they follow the same
path; `results_hr_hull.csv` (`eval_hull_rerun.py`) holds the chain time of
every run with a breakpoint file, read from the `Block hull` log lines in
`hull_lines_*.txt`.

Further columns: `du_ph1`, `du_ph2`, `pr_ph1`, `pr_ph2` iterations of the
dual and primal simplex method in phases 1 and 2; `taboo_exits`,
`dual_cleanups`, `dual_refines` counts from the HiGHS log;
`run_time_exact`, `iterate_time`, `rebuild_time`, `cleanup_time` the split
of the run time (log line `Primal time split`); `stall_switches` how often
the stall switch fired; `bp_read_time` the time for reading the breakpoint
file. For Gurobi these columns are 0.

`test_instances_fix.txt` is the test list (instance and number of
breakpoints per line, 2,533 runs of 700 instances).
`instance_stats_noscale.csv` holds size and block structure of every LP of
the test set; `highs_unreadable` marks the LPs HiGHS cannot read.
`make_instance_stats.py` computes it in two steps: `scan` reads the LP and
breakpoint files (regenerated with the generator) and writes
`instance_stats_raw_noscale.csv`; `finish` adds family and readability and
writes `instance_stats_noscale.csv` (from the raw file in this folder:
`python make_instance_stats.py finish --raw instance_stats_raw_noscale.csv`).

## Code and runs

TRICERATOPS ran in two development states of the code in `../triceratops/`,
both built with CMake in Release mode:

- state A (4 December 2026): computes the chains of the blocks from the
  matrix inside the run clock, as `../triceratops/` does;
- state B (24 November 2026): takes the chains from the breakpoint file;
  it ran only arms without breakpoint file.

`../triceratops/` is a later, cleaned-up state with checks of the breakpoint
file added. On the 80 example LPs of `../examples/` it gives the same
status, iteration count and objective value as state A in the study. H13
and H13-primal ran the unmodified HiGHS v1.13.1 (tag `v1.13.1` of
https://github.com/ERGO-Code/HiGHS), GRB Gurobi 13.0.3 through gurobipy.

All runs were made on Intel Xeon (Ice Lake) nodes of the cluster Woody at
NHR@FAU, one run per task on one core, time limit 3600 s, with a load of
3 s on the core right before each solve. Each run of TRI was followed by
the same run of lambda-MIP in the same task, so that both see the same
load; H13 and H13-primal likewise. TRI, lambda-MIP, H13, H13-primal, GRB,
TRI with perturbation from the start and lambda-MIP with the perturbation
policy of TRI ran every run of the test list. The stall switch after 5,000
iterations ran on the 275 runs on which an earlier run of TRI needed at
least 5,000 phase-2 iterations or did not end optimal, the switch after
50,000 iterations on the 4 runs on which the switch after 20,000 iterations
fired; on all other runs they follow the path of TRI. The three lambda-MIP
runs with presolve or Devex ran on the 79 readable runs that TRI or
lambda-MIP did not solve.

The LPs were generated with the generator in `../generator/` and the
options

```
--num_breakpoints N --save_lp 1 --solve_lp 0 --mip_method 0
--breakpoint_creation_method 1 --scaling 0 --combine_univariate 1
--lp_method 4   (LP)   or   --lp_method 8   (breakpoint file)
```

License: the data files (CSV and TXT outside `solvers/`) are under CC BY
4.0, the scripts and option files under the MIT license; see `../LICENSE`.
