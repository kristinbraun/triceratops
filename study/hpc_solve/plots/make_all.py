"""Run every plot and table script. Usage: python make_all.py [--no-usetex]

First pass on the full test set, second pass with the subset ALLBP
(common.set_subset("allbp")), whose outputs carry the suffix _allbp, a
third pass with the subset NOFAIL for summary_chapter_nofail,
speedup_breakpoints_nofail and scatter_runtime_main_nofail (Table 7.2,
Figures 7.1 and 7.2), and a fourth pass with the subset COMPLETE for
summary_chapter_complete (Table 7.3). Last, make_appendix.py writes the
tables of the appendix (appendix_*.tex, Tables A1, A3, A4) and
write_run_sets.py the run sets as plain files (run_sets/). PLOTS_SUBSET is
ignored here.
"""

import os
import sys

if "--no-usetex" in sys.argv:
    os.environ["PLOTS_USETEX"] = "0"

import common  # noqa: E402
import make_tables  # noqa: E402
import plot_breakpoint_scaling  # noqa: E402
import plot_clock  # noqa: E402
import plot_decomposition  # noqa: E402
import plot_performance_profiles  # noqa: E402
import plot_scatter  # noqa: E402
import plot_slopes  # noqa: E402
import plot_status  # noqa: E402
import plot_time_split  # noqa: E402
import plot_variants  # noqa: E402

common.set_subset("")
for module in (make_tables, plot_status, plot_performance_profiles, plot_scatter, plot_breakpoint_scaling,
               plot_decomposition, plot_clock, plot_slopes, plot_time_split, plot_variants):
    print("==", module.__name__)
    module.main()

common.set_subset("allbp")
for module in (make_tables, plot_scatter, plot_breakpoint_scaling, plot_decomposition, plot_time_split):
    print("== %s (subset allbp)" % module.__name__)
    module.main()

# Table 7.2 and Figures 7.1, 7.2 of the paper: the runs (per breakpoint count) on which none of
# the five solvers fails (time limits allowed), suffix _nofail
common.set_subset("nofail")
for module in (make_tables, plot_breakpoint_scaling, plot_scatter):
    print("== %s (subset nofail)" % module.__name__)
    module.main()

# Table 7.3 of the paper: the complete instances without failures, suffix _complete
common.set_subset("complete")
print("== make_tables (subset complete)")
make_tables.main()

# Tables of the appendix that back numbers of chapter 7; they set their subsets themselves.
# appendix_variants needs the file of the stall arms that eval_variants.py writes.
import make_appendix  # noqa: E402
print("== make_appendix")
make_appendix.main()

# The run sets above as plain files (run_sets/)
import write_run_sets  # noqa: E402
print("== write_run_sets")
write_run_sets.main()
