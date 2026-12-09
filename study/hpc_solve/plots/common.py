"""Shared loading, classification and styling for the evaluation scripts.

Data set (environment variable PLOTS_DATA): "noscale", the default, is the
computational study of the paper; its result files are named in FIX_FILES
below and lie one directory up, in hpc_solve/. "fix" and "decomposed" are
earlier studies on other LPs; their result files are not part of the
archive.

All result files share the columns instance, breakpoints, arm,
model_status, objective, iterations, runtime, exit_code, time, ... Every
arm runs on one thread. Runtimes never include reading the model.

Conventions used by every script:

- A run is identified by (instance, breakpoints). The test set is the list
  of runs in TEST_LIST without EXCLUDED_RUNS; rows for other runs are
  ignored. If a run occurs more than once in a file, the row with the
  latest timestamp is kept.
- Status classes: "solved" (Optimal or Infeasible), "time limit"
  (Time limit reached) and "failed" (any other status, no status, crash,
  missing row).
- Runs that no HiGHS arm can read (no model status and exit code 255 in
  every HiGHS arm) count as failed for every HiGHS arm in comparisons with
  Gurobi, which reads them. Comparisons of HiGHS arms only leave them out
  (highs_runs()). The subsets "nofail" and "complete" leave them out like
  every run on which one of CHAPTER_ARMS fails.
- Runs on which the solvers contradict each other on feasibility
  (STATUS_CONFLICT_RUNS) count as failed for every arm.
- The runtimes of the arms with a breakpoint file include the time of
  computing the lower and upper chains of the blocks (see HULL_IN_RUNTIME).
- Runtimes below TIME_FLOOR are raised to TIME_FLOOR, the resolution of the
  HiGHS log, so that a recorded 0.00 s does not produce infinite ratios.
- Every comparison is taken over the same runs for all arms, and an
  unsolved run never helps an arm: in shifted geometric means and runtime
  ratios it counts with TIME_LIMIT, in performance profiles as infinitely
  slow.
- Results are reported per breakpoint count, never pooled.
- Every comparison is also reported on the runs of at least MIN_SLOW_TIME
  (hard()): the slowest of the compared arms needs at least 1 s, unsolved
  counting with the time limit. Those outputs carry HARD_SUFFIX.

Subsets of the test set (PLOTS_SUBSET or set_subset()):

- "nofail": the runs on which none of CHAPTER_ARMS fails, chosen per
  breakpoint count (nofail_runs()).
- "complete": the instances with all four runs in "nofail"
  (complete_instances()).
- "allbp": the instances that TRI and LAM solve at all four breakpoint
  counts, on PLOTS_DATA=noscale only complete ones (allbp_instances()), for
  the runtime decomposition. It drops the instances on which TRI or LAM
  fails, so it is reported only next to the full set.

With a subset active, load() keeps only its runs and every output name gets
the suffix in SUBSET_SUFFIXES (out_name()), so the outputs on the full test
set are never overwritten.
"""

import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(HERE)

# Data set (environment variable PLOTS_DATA, see the module docstring):
# - "noscale": the study of the paper, on the LPs generated with --scaling 0;
#   outputs in figures/ and tables/.
# - "fix": an earlier study on the LPs with normalized breakpoint data;
#   outputs in figures_fix/ and tables_fix/. Arms that were not run there
#   are skipped (has_arms()).
# - "decomposed": an earlier study on LPs in which every nonlinear
#   expression is decomposed to depth 1; outputs in figures_decomposed/ and
#   tables_decomposed/.
DATASETS = ("noscale", "fix", "decomposed")
DATASET = os.environ.get("PLOTS_DATA", "noscale")
if DATASET not in DATASETS:
    raise ValueError("unknown PLOTS_DATA %r, expected one of %s" % (DATASET, DATASETS))
if DATASET == "noscale":
    TEST_LIST = os.path.join(DATA_DIR, "test_instances_fix.txt")
    INSTANCE_STATS = os.path.join(DATA_DIR, "instance_stats_noscale.csv")
    FIG_DIR = os.path.join(HERE, "figures")
    TABLE_DIR = os.path.join(HERE, "tables")
elif DATASET == "fix":
    TEST_LIST = os.path.join(DATA_DIR, "test_instances_fix.txt")
    INSTANCE_STATS = os.path.join(DATA_DIR, "instance_stats_fix.csv")
    FIG_DIR = os.path.join(HERE, "figures_fix")
    TABLE_DIR = os.path.join(HERE, "tables_fix")
else:
    TEST_LIST = os.path.join(DATA_DIR, "test_instances.txt")
    INSTANCE_STATS = os.path.join(DATA_DIR, "instance_stats.csv")
    FIG_DIR = os.path.join(HERE, "figures_decomposed")
    TABLE_DIR = os.path.join(HERE, "tables_decomposed")

TIME_LIMIT = 3600.0
TIME_FLOOR = 0.01
TIME_SHIFT = 1.0
ITER_SHIFT = 10.0
# runs of at least MIN_SLOW_TIME: the slowest arm of a comparison needs at
# least this long, an unsolved run counting with the time limit (see hard())
MIN_SLOW_TIME = 1.0
HARD_SUFFIX = "_hard"
BREAKPOINTS = (10, 100, 1000, 10000)
BREAKPOINT_LABELS = {10: "10", 100: "100", 1000: "1,000", 10000: "10,000"}

# key in the csv "arm" column -> file, label, colour, marker, linestyle. The
# files are those of PLOTS_DATA=decomposed; for the other data sets FIX_FILES
# below replaces them. Colour identifies the solver (Okabe-Ito hues; separation under colour
# vision deficiency checked in OKLab), linestyle the LP: the two main arms
# solid, benchmarks on the full LP dashed, on the extreme LP dotted with the
# colour and an open version of the marker of the same solver on the full LP.
# TRICERATOPS with perturbation (TRI-p) and without bound shifting (TRI-ns)
# are drawn in a lighter blue, dash-dotted and dotted, so that they stay apart
# from TRI.
ARMS = {
    "with_noperturb_update_default": ("results_fix2.csv", "TRI", "#0072B2", "o", "-"),
    "without_update_default": ("results_fix2.csv", r"$\lambda$", "#D55E00", "s", "-"),
    "default_clean": ("results_default_clean.csv", "H13", "#009E73", "D", "--"),
    "default_nopresolve_clean": ("results_default_clean.csv", "H13-np", "#E69F00", "^", "--"),
    "default_1151": ("results_default_1151.csv", "H15", "#CC79A7", "v", "--"),
    "default_1151_extreme": ("results_default_1151_extreme.csv", "H15-x", "#CC79A7", "v", ":"),
    "gurobi": ("results_gurobi.csv", "GRB", "#333333", "P", "--"),
    "gurobi_extreme": ("results_gurobi_extreme.csv", "GRB-x", "#333333", "P", ":"),
    "with_update_default": ("results_variants.csv", "TRI-p", "#56B4E9", "^", "-."),
    "with_noshift": ("results_hset_fix.csv", "TRI-ns", "#56B4E9", "D", ":"),
    # the two stall thresholds are completed with the TRI runs on which they
    # follow the same path (results_*variants_full.csv, eval_variants.py)
    "without_noperturb": ("results_variants.csv", r"$\lambda$-np", "#D55E00", "s", "-."),
    "without_noperturb_stall": ("results_variants.csv", r"$\lambda$-s", "#D55E00", "s", ":"),
    "with_noperturb_stall5000": ("results_variants_full.csv", "TRI-5k", "#0072B2", "o", "-."),
    "with_noperturb_stall50000": ("results_variants_full.csv", "TRI-50k", "#0072B2", "o", ":"),
}
if DATASET == "fix":
    # earlier study on the LPs with normalized breakpoint data
    FIX_FILES = {
        "with_noperturb_update_default": "results_warm_tri_lambda.csv",
        "without_update_default": "results_warm_tri_lambda.csv",
        "default_clean": "results_warm_default_clean.csv",
        "primal_default_clean": "results_warm_default_clean.csv",
        "gurobi": "results_warm_gurobi.csv",
        "with_update_default": "results_warm_variants.csv",
        "without_noperturb": "results_warm_variants.csv",
        "without_noperturb_stall": "results_warm_variants.csv",
        "with_noperturb_stall5000": "results_warm_variants_full.csv",
        "with_noperturb_stall50000": "results_warm_variants_full.csv",
    }
if DATASET == "noscale":
    # the study of the paper. results_hr_*: TRI, LAM, TRI-p and the stall
    # arms, run with the code that computes the chains of the blocks inside
    # the run clock (state A in study/README.md), TRI and LAM in the same job;
    # the stall arms completed with the TRI runs by eval_variants.py.
    # results_ns_*: the arms without breakpoint file (state B, HiGHS 1.13.1,
    # Gurobi).
    FIX_FILES = {
        "with_noperturb_update_default": "results_hr_tri_lambda.csv",
        "without_update_default": "results_hr_tri_lambda.csv",
        "default_clean": "results_ns_h13.csv",
        "primal_default_clean": "results_ns_h13.csv",
        "gurobi": "results_ns_grb.csv",
        "with_update_default": "results_hr_variants.csv",
        "without_noperturb": "results_ns_variants.csv",
        "without_noperturb_stall": "results_ns_variants.csv",
        "with_noperturb_stall5000": "results_hr_variants_full.csv",
        "with_noperturb_stall50000": "results_hr_variants_full.csv",
    }
if DATASET in ("noscale", "fix"):
    # arms that exist only on these LPs: label, colour, marker, linestyle
    FIX_ONLY_STYLES = {
        "primal_default_clean": ("H13-primal", "#CC79A7", "v", "--"),
    }
    ARMS = {arm: (FIX_FILES[arm],) + (ARMS[arm][1:] if arm in ARMS else FIX_ONLY_STYLES[arm])
            for arm in FIX_FILES}
# full names of the abbreviations, for console output
LONG_NAMES = {
    "with_noperturb_update_default": "TRICERATOPS",
    "without_update_default": "lambda-MIP",
    "default_clean": "HiGHS 1.13.1",
    "default_nopresolve_clean": "HiGHS 1.13.1, no presolve",
    "primal_default_clean": "HiGHS 1.13.1, primal simplex",
    "default_1151": "HiGHS 1.15.1",
    "default_1151_extreme": "HiGHS 1.15.1, extreme bp",
    "gurobi": "Gurobi 13.0.3",
    "gurobi_extreme": "Gurobi 13.0.3, extreme bp",
    "with_update_default": "TRICERATOPS + perturbation",
    "with_noshift": "TRICERATOPS, no shift",
    "without_noperturb": "lambda-MIP, no perturbation",
    "without_noperturb_stall": "lambda-MIP, perturbation policy of TRI",
    "with_noperturb_stall5000": "TRICERATOPS, stall threshold 5000",
    "with_noperturb_stall50000": "TRICERATOPS, stall threshold 50000",
}
# rows written before RUN_START belong to other runs under the same arm name
RUN_START = {}
# runs no HiGHS arm can read, filled by load()
UNREADABLE = set()
# runs whose solvers contradict each other on feasibility: which status is
# right is not known, so the run counts as failed for every arm (status
# kept). PLOTS_DATA=noscale:
#   t_clay0204hfsg, 10: lambda Infeasible, H13, H13-primal, GRB Optimal
#     (TRI Solve error);
#   t_ex4_1_4, 10,000: lambda Optimal, all others Infeasible;
#   t_ex4_1_7, 1,000: all HiGHS arms Infeasible, GRB Optimal.
STATUS_CONFLICT_RUNS = ({("t_clay0204hfsg", 10), ("t_ex4_1_4", 10000), ("t_ex4_1_7", 1000)}
                        if DATASET == "noscale" else set())
# runs left out of the test set: t_sfacloc2_2_80 at 10,000 breakpoints has a
# full LP but neither a breakpoint file nor an extreme LP, so the arms that
# need them could not run (an error of the generation, not of a solver)
EXCLUDED_RUNS = {("t_sfacloc2_2_80", 10000)}
HIGHS_ARMS = tuple(arm for arm in ARMS if not arm.startswith("gurobi"))
# TRICERATOPS with the perturbation of HiGHS (the options of lambda-MIP),
# without perturbation (the main arm) and without perturbation and bound
# shifting
TRIP = "with_update_default"
TRI = "with_noperturb_update_default"
TRINS = "with_noshift"
LAM = "without_update_default"
# 1. TRICERATOPS against lambda-MIP
MAIN_TRI = TRI
MAIN_ARMS = (MAIN_TRI, LAM)
# 2. the options of TRICERATOPS, one at a time (plot_variants.py)
PERTURBATION_ARMS = (TRIP, TRI)
SHIFT_ARMS = (TRI, TRINS)
SETTINGS_ARMS = (TRI, TRIP, TRINS)
# 3. TRI against the standard solvers
BENCHMARK_ARMS = (TRI,) + tuple(arm for arm in ARMS if arm.startswith(("default", "primal_default", "gurobi")))
# the four primal simplex arms (tables/variants.*) and all arms
PRIMAL_ARMS = MAIN_ARMS + (TRIP, TRINS)
ALL_ARMS = tuple(ARMS)


def has_arms(arms):
    """True if every arm of `arms` has results in the active data set."""
    return all(arm in ARMS for arm in arms)
# the five solvers of the paper: TRI, lambda-MIP, H13, H13-primal and GRB
CHAPTER_ARMS = tuple(arm for arm in (TRI, LAM, "default_clean", "primal_default_clean", "gurobi") if arm in ARMS)

# subsets of the test set (module docstring), "" = full test set
SUBSET_SUFFIXES = {"": "", "allbp": "_allbp", "nofail": "_nofail", "complete": "_complete"}
SUBSET = ""
_ALLBP = None
_NOFAIL = None
_COMPLETE = None

SOLVED = "solved"
TIMELIMIT = "time limit"
FAILED = "failed"

# Computing the lower and upper chains of the blocks: only the arms with a
# breakpoint file (TRI and its variants) need them, and their runtime
# includes it; reading the LP and the breakpoint file is excluded for every
# arm. On PLOTS_DATA=noscale TRI computes the chains inside its run clock, so
# nothing is added (HULL_IN_RUNTIME); add_hull() only fills the column
# hull_sec with the chain time logged in the run (results_hr_hull.csv,
# written by eval_hull_rerun.py; a few values are missing, see there).
# ADD_HULL adds a separately measured time; it is not used.
HULL_IN_RUNTIME = DATASET == "noscale"
HULL_FILE = os.path.join(DATA_DIR, "results_hr_hull.csv")
ADD_HULL = False
_HULL = None


def block_arm(arm):
    """True for the arms that read the breakpoint file (TRI and variants)."""
    return arm.startswith("with_")


def hull_times():
    """Chain time in seconds per (instance, breakpoints) from the TRI rows of
    HULL_FILE (the chains are the same for every block arm); runs without a
    value are missing, an empty series if the file does not exist yet."""
    global _HULL
    if _HULL is None:
        if not os.path.exists(HULL_FILE):
            _HULL = pd.Series(dtype=float, index=pd.MultiIndex.from_tuples([], names=["instance", "breakpoints"]))
            return _HULL
        h = pd.read_csv(HULL_FILE, dtype={"instance": str})
        h = h[(h["arm"] == TRI) & pd.to_numeric(h["hull_sec"], errors="coerce").notna()]
        _HULL = h.set_index(["instance", "breakpoints"])["hull_sec"].astype(float)
    return _HULL


def add_hull(frame, columns=("runtime",)):
    """Store the chain time in column hull_sec for the rows of block arms
    (column arm; 0 for other arms, NaN where no value was logged). With
    ADD_HULL (separate measurement, not used) also add it to `columns`;
    with HULL_IN_RUNTIME the runtimes already contain it."""
    frame = frame.copy()
    if not (ADD_HULL or HULL_IN_RUNTIME):
        frame["hull_sec"] = 0.0
        return frame
    keys = pd.MultiIndex.from_frame(frame[["instance", "breakpoints"]])
    hull = pd.Series(hull_times().reindex(keys).to_numpy(), index=frame.index)
    is_block = frame["arm"].map(block_arm).astype(bool)
    frame["hull_sec"] = hull.where(is_block, 0.0)
    if ADD_HULL:
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce") + frame["hull_sec"].fillna(0.0)
    return frame


def usetex():
    return plt.rcParams["text.usetex"]


def label(arm):
    """Abbreviation of the arm in figures (ARMS); the paper explains them in a
    table of the arms."""
    return ARMS[arm][1]


def pct():
    """A percent sign that survives LaTeX."""
    return r"\%" if usetex() else "%"


def color(arm):
    return ARMS[arm][2]


def marker(arm):
    return ARMS[arm][3]


def linestyle(arm):
    return ARMS[arm][4]


def line_style(arm, markers=True):
    """Keyword arguments for plot(): the main arms thicker and on top."""
    main = arm in PRIMAL_ARMS
    style = {"color": color(arm), "linestyle": linestyle(arm), "linewidth": 1.5 if main else 1.0,
             "zorder": 3 if main else 2, "label": label(arm)}
    if markers:
        style.update(marker=marker(arm), markersize=4 if main else 3.5, markeredgewidth=0.8,
                     markerfacecolor="white" if open_marker(arm) else color(arm))
    return style


def open_marker(arm):
    return arm.endswith("_extreme")


def setup_style():
    """Paper style: all text typeset by LaTeX in Computer Modern, the font of
    the paper (amsart, 11pt), at 9pt. Set PLOTS_USETEX=0 to fall back to
    matplotlib's own text rendering where no LaTeX is installed."""
    usetex = os.environ.get("PLOTS_USETEX", "1") == "1"
    plt.rcParams.update(
        {
            "text.usetex": usetex,
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#333333",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 4,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linewidth": 0.4,
            "grid.color": "#E6E6E6",
            "axes.axisbelow": True,
            "axes.titlepad": 4,
            "legend.frameon": False,
            "legend.handlelength": 2.4,
            "legend.columnspacing": 1.2,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )
    # fontTools warns about font file timestamps when subsetting into the PDF
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    if usetex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


# Text width of the journal version (svjour3, option smallextended): 11.9 cm, about 338.6pt.
# Until 9 December 2026 the figures were drawn at 360pt, the width of the amsart preprint.
TEXT_WIDTH = 11.9 / 2.54


def fig_legend(fig, ax):
    """Legend above the figure in the order of ARMS: up to five entries in
    one row, more in two rows, so that each column holds a pair (a solver on
    the full and on the extreme LP); matplotlib fills legends column by
    column. An odd first entry (TRI before the benchmarks) gets a column of
    its own."""
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 5 and len(handles) % 2:
        blank = matplotlib.lines.Line2D([], [], linestyle="none")
        handles, labels = handles[:1] + [blank] + handles[1:], labels[:1] + [""] + labels[1:]
    ncol = len(handles) if len(handles) <= 5 else (len(handles) + 1) // 2
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol)


def set_subset(name):
    """Select the subset of the test set: "" (full), "allbp", "nofail" or
    "complete"."""
    global SUBSET
    if name not in SUBSET_SUFFIXES:
        raise ValueError("unknown subset %r, expected one of %s" % (name, sorted(SUBSET_SUFFIXES)))
    SUBSET = name


def out_name(name):
    """Output name with the suffix of the active subset ("" on the full set)."""
    return name + SUBSET_SUFFIXES[SUBSET]


def allbp_instances():
    """Instances with a run at all four breakpoint counts in the test set that
    both TRI and LAM solve at all four counts. On PLOTS_DATA=noscale only
    instances of complete_instances(), so that the runtime decomposition
    uses a subset of the complete instances."""
    global _ALLBP
    if _ALLBP is None:
        keys = test_keys()
        keys = keys[keys["breakpoints"].isin(BREAKPOINTS)]
        counts = keys.groupby("instance")["breakpoints"].nunique()
        keep = set(counts[counts == len(BREAKPOINTS)].index)
        for arm in (TRI, LAM):
            f = keys.merge(_read_arm(arm)[0], on=["instance", "breakpoints"], how="left")
            solved = f["model_status"].map(classify).eq(SOLVED)
            per_instance = solved.groupby(f["instance"]).sum()
            keep &= set(per_instance[per_instance == len(BREAKPOINTS)].index)
        if DATASET == "noscale":
            keep &= complete_instances()
        _ALLBP = frozenset(keep)
    return _ALLBP


def nofail_runs():
    """Runs (instance, breakpoints) of the test set on which none of the
    solvers of the chapter (CHAPTER_ARMS) fails; runs at the time limit are
    allowed. Taken per breakpoint count, so an instance may be in at one count
    and out at another. All five solvers decide, so that the selection
    favours none of them."""
    global _NOFAIL
    if _NOFAIL is None:
        keys = test_keys()
        keys = keys[keys["breakpoints"].isin(BREAKPOINTS)]
        keep = set(map(tuple, keys[["instance", "breakpoints"]].to_numpy()))
        for arm in CHAPTER_ARMS:
            f = keys.merge(_read_arm(arm)[0], on=["instance", "breakpoints"], how="left")
            failed = f["model_status"].map(classify).fillna(FAILED).eq(FAILED)
            keep -= set(map(tuple, f.loc[failed, ["instance", "breakpoints"]].to_numpy()))
        # contradicting status counts as failure for every arm
        keep -= STATUS_CONFLICT_RUNS
        _NOFAIL = frozenset(keep)
    return _NOFAIL


def complete_instances():
    """Complete instances without failures: the instances with a run at all
    four breakpoint counts in the test set on none of which a solver of
    CHAPTER_ARMS fails (all four runs in nofail_runs()); runs at the time
    limit are allowed. The same instances at every breakpoint count, for the
    comparison along the breakpoints."""
    global _COMPLETE
    if _COMPLETE is None:
        keys = test_keys()
        keys = keys[keys["breakpoints"].isin(BREAKPOINTS)]
        nofail = nofail_runs()
        keys = keys[[k in nofail for k in zip(keys["instance"], keys["breakpoints"])]]
        counts = keys.groupby("instance")["breakpoints"].nunique()
        _COMPLETE = frozenset(counts[counts == len(BREAKPOINTS)].index)
    return _COMPLETE


def restrict_subset(frame):
    """Rows of `frame` (column "instance") in the active subset."""
    if SUBSET == "allbp":
        return frame[frame["instance"].isin(allbp_instances())]
    if SUBSET == "nofail":
        keys = pd.MultiIndex.from_frame(frame[["instance", "breakpoints"]])
        return frame[keys.isin(list(nofail_runs()))]
    if SUBSET == "complete":
        return frame[frame["instance"].isin(complete_instances())]
    return frame


def save(fig, name):
    """Write name.pdf and name.png to FIG_DIR, with the suffix of the active
    subset (out_name)."""
    name = out_name(name)
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        try:
            fig.savefig(os.path.join(FIG_DIR, "%s.%s" % (name, ext)), dpi=300)
            print("wrote figures/%s.%s" % (name, ext))
        except PermissionError:
            print("WARNING: figures/%s.%s is locked (open in a viewer?), not written" % (name, ext))
    plt.close(fig)


def classify(status):
    if status in ("Optimal", "Infeasible"):
        return SOLVED
    if status == "Time limit reached":
        return TIMELIMIT
    return FAILED


HIGHS_EXIT_CODES = {"Optimal": 0, "Infeasible": 0, "Time limit reached": 1, "Unknown": 1}


def _read_arm(arm):
    path = os.path.join(DATA_DIR, ARMS[arm][0])
    frame = pd.read_csv(path, dtype={"model_status": str, "instance": str})
    frame = frame[frame["arm"] == arm].copy()
    if os.path.basename(path).startswith("results_hr_"):
        # the solve scripts of these runs recorded the exit code of the grep
        # that copies the Block hull lines, not that of highs (0 in every row).
        # The exit code of highs is a function of the model status (0 Optimal/Infeasible, 1 Time limit
        # reached/Unknown, 255 otherwise and without status: kOk, kWarning,
        # kError), so it is restored from the status
        frame["exit_code"] = frame["model_status"].map(HIGHS_EXIT_CODES).fillna(255).astype(int)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    if arm in RUN_START:
        frame = frame[frame["time"] >= pd.Timestamp(RUN_START[arm])]
    before = len(frame)
    frame = frame.sort_values("time").drop_duplicates(["instance", "breakpoints"], keep="last")
    columns = tuple(col for col in ("runtime", "run_time_exact") if col in frame.columns)
    frame = add_hull(frame, columns)
    return frame, before - len(frame)


def test_keys():
    """The runs (instance, breakpoints) of the test set: TEST_LIST without
    EXCLUDED_RUNS."""
    keys = pd.read_csv(TEST_LIST, sep=" ", header=None, names=["instance", "breakpoints"])
    keys["instance"] = keys["instance"].str.replace(".osil", "", regex=False)
    keys = keys.drop_duplicates()
    excluded = pd.MultiIndex.from_frame(keys[["instance", "breakpoints"]]).isin(list(EXCLUDED_RUNS))
    return keys[~excluded].reset_index(drop=True)


def load(arms=ALL_ARMS, verbose=True):
    """Return one row per (instance, breakpoints, arm).

    Columns: instance, breakpoints, arm, status, cls, objective, iterations,
    runtime (raw), time_eff (floored, inf if unsolved), time_par (floored,
    TIME_LIMIT if unsolved), iterations_eff (inf if unsolved).
    Every arm gets a row for every run of the test set; a run missing from
    an arm's file is a failure. With a subset active (SUBSET), only the runs
    of its instances.
    """
    frames = {}
    for arm in set(arms) | set(HIGHS_ARMS):
        frames[arm], dropped = _read_arm(arm)
        if verbose and dropped and arm in arms:
            print("%s: %d duplicate rows dropped (older timestamp)" % (ARMS[arm][0] + "/" + arm, dropped))

    keys = test_keys()

    # runs no HiGHS arm could read
    unreadable = None
    for arm in HIGHS_ARMS:
        f = frames[arm]
        bad = f[f["model_status"].isna() & (f["exit_code"] == 255)][["instance", "breakpoints"]]
        bad = set(map(tuple, bad.to_numpy()))
        unreadable = bad if unreadable is None else unreadable & bad
    UNREADABLE.clear()
    UNREADABLE.update(unreadable)
    if verbose:
        print("test set: %d runs (%d instances), %d of them unreadable for every HiGHS arm (counted as failed;"
              " left out of the comparisons of HiGHS arms only)" % (len(keys), keys["instance"].nunique(),
                                                                   len(unreadable)))

    rows = []
    for arm in arms:
        f = keys.merge(frames[arm], on=["instance", "breakpoints"], how="left")
        f["arm"] = arm
        missing = f["exit_code"].isna().sum()
        if verbose and missing:
            print("%s: %d runs missing, counted as failed" % (label_plain(arm), missing))
        rows.append(f)
    data = pd.concat(rows, ignore_index=True)
    data["status"] = data["model_status"].fillna("no status")
    data["cls"] = data["model_status"].map(classify).fillna(FAILED)
    data["objective"] = pd.to_numeric(data["objective"], errors="coerce")
    data["runtime"] = pd.to_numeric(data["runtime"], errors="coerce")
    if ADD_HULL:
        # solved by a block arm but no hull time: should not occur (every run
        # TRI reads has one); counted and kept without hull time
        block = data["arm"].map(block_arm).astype(bool)
        lost = block & (data["cls"] == SOLVED) & data["hull_sec"].isna()
        over = (data["cls"] == SOLVED) & (data["runtime"] > TIME_LIMIT)
        data.loc[over, "cls"] = TIMELIMIT
        if verbose:
            print("hull time added to the block arms%s%s" % (
                "; %d solved runs without hull time" % lost.sum() if lost.any() else "",
                "; %d solved runs over the time limit with it, counted as time limit" % over.sum()
                if over.any() else ""))
    if STATUS_CONFLICT_RUNS:
        conflict = pd.MultiIndex.from_frame(data[["instance", "breakpoints"]]).isin(list(STATUS_CONFLICT_RUNS))
        data.loc[conflict, "cls"] = FAILED
        if verbose:
            print("%d runs with contradicting status counted as failed for every arm"
                  % len(data.loc[conflict, ["instance", "breakpoints"]].drop_duplicates()))
    data["iterations"] = pd.to_numeric(data["iterations"], errors="coerce")
    solved = data["cls"] == SOLVED
    floored = data["runtime"].clip(lower=TIME_FLOOR)
    data["time_eff"] = np.where(solved, floored, np.inf)
    data["time_par"] = np.where(solved, floored.clip(upper=TIME_LIMIT), TIME_LIMIT)
    data["iterations_eff"] = np.where(solved, data["iterations"].clip(lower=1), np.inf)
    if SUBSET:
        data = restrict_subset(data)
        if verbose:
            print("subset %s: %d instances, %d runs" % (SUBSET, data["instance"].nunique(),
                                                         len(data[["instance", "breakpoints"]].drop_duplicates())))
    return data[["instance", "breakpoints", "arm", "status", "cls", "objective", "iterations",
                 "runtime", "time_eff", "time_par", "iterations_eff", "exit_code"]]


def highs_runs(data):
    """Rows of `data` without the runs no HiGHS arm can read (UNREADABLE),
    for the comparisons of HiGHS arms only: there these runs fail for every
    arm alike and say nothing about the comparison."""
    keys = pd.MultiIndex.from_frame(data[["instance", "breakpoints"]])
    return data[~keys.isin(list(UNREADABLE))]


def label_plain(arm):
    """Full name without LaTeX, for console output."""
    return LONG_NAMES[arm]


def label_short(arm):
    """Abbreviation without LaTeX, for csv files."""
    return ARMS[arm][1].replace(r"$\lambda$", "lambda")


def wide(data, column):
    """Pivot to index (instance, breakpoints), one column per arm."""
    return data.pivot(index=["instance", "breakpoints"], columns="arm", values=column)


def hard(data, arms):
    """Runs of at least MIN_SLOW_TIME for a comparison of `arms`.

    Returns the (instance, breakpoints) index of the runs on which the
    slowest of `arms` needs at least MIN_SLOW_TIME, an unsolved run counting
    with the time limit. The subset depends on the compared arms only, never
    on which of them is faster, so it favours none of them.
    """
    slowest = wide(data[data["arm"].isin(arms)], "time_par")[list(arms)].max(axis=1)
    return slowest.index[slowest >= MIN_SLOW_TIME]


def restrict(data, index):
    """Rows of `data` whose run (instance, breakpoints) is in `index`."""
    keys = pd.MultiIndex.from_frame(data[["instance", "breakpoints"]])
    return data[keys.isin(index)]


def sgm(values, shift):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan
    return float(np.exp(np.mean(np.log(values + shift))) - shift)


def performance_ratios(table):
    """Dolan-More ratios per row of a wide table; inf where unsolved.

    Rows that no arm solved are dropped from the ratios but stay in the
    denominator of the profile (via len(table)).
    """
    best = table.min(axis=1)
    keep = np.isfinite(best)
    return table[keep].div(best[keep], axis=0)


def profile_curve(ratios, total, tau_max):
    """Step function tau -> share of total runs with ratio <= tau."""
    r = np.sort(np.asarray(ratios, dtype=float))
    r = r[np.isfinite(r)]
    taus = np.concatenate(([1.0], r[(r > 1.0) & (r <= tau_max)], [tau_max]))
    shares = np.searchsorted(r, taus, side="right") / float(total)
    return taus, shares


def breakpoint_title(b):
    return "%s breakpoints" % breakpoint_power(b)


def breakpoint_power(b):
    """Breakpoint count as a power of ten, for ticks and narrow titles."""
    return r"$10^{%d}$" % round(np.log10(b))


def breakpoint_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(BREAKPOINTS)
    ax.set_xticklabels([breakpoint_power(b) for b in BREAKPOINTS])
    ax.minorticks_off()
    ax.set_xlabel("breakpoints")


# the subset from the environment, e.g. PLOTS_SUBSET=allbp python plot_scatter.py
set_subset(os.environ.get("PLOTS_SUBSET", ""))
