# TRICERATOPS: code and example instances

Code and data accompanying the paper

> Kristin Braun and Florian Rösel: *Pricing in Logarithmic Time: The Primal
> Simplex Method on LP Relaxations of Piecewise Linear MIPs* (submitted).

TRICERATOPS (TRIple-Column Extreme-point Reduced-cost Affine Toolkit for
Optimized Primal Simplex) is a modification of the primal simplex method of
HiGHS for LP relaxations of piecewise linear approximations of MINLPs. How to
cite the paper and the software is given in `CITATION.cff`.

| Folder | Content |
| --- | --- |
| `triceratops/` | source of TRICERATOPS: HiGHS 1.13.1 with block pricing in the primal simplex method |
| `generator/` | generator of the LPs and breakpoint files, and the presolved MINLPLib instances of the test set |
| `examples/` | 20 LPs of the test set at 10, 100, 1,000 and 10,000 breakpoints with their breakpoint files |
| `study/` | per-run results of the computational study and the scripts that compute the tables and figures of the paper (see `study/README.md`) |
| `triceratops_vs_highs-1.13.1.patch` | all changes of TRICERATOPS against HiGHS v1.13.1 as one patch |

In the git repository, the first commit (tag `highs-v1.13.1`, branch
`upstream`) holds the files of HiGHS v1.13.1 that `triceratops/` keeps,
unchanged; the next commit on `main` adds the TRICERATOPS changes. So
`git diff highs-v1.13.1 main -- triceratops` shows every change against
HiGHS. A GitHub Actions workflow (`.github/workflows/ci.yml`) builds
TRICERATOPS and checks example runs against the study (see Examples).

## TRICERATOPS

TRICERATOPS is a modification of HiGHS 1.13.1. Every change is marked in
the source: changed blocks are enclosed in `// TRICERATOPS begin` and
`// TRICERATOPS end`, single changed lines end with `// TRICERATOPS`, and the
new files in `highs/custom/` (reading the breakpoint file, block structure)
start with a header line. Most changes are in `highs/simplex/HEkkPrimal.cpp`
and `highs/simplex/HEkk.cpp`.

`triceratops_vs_highs-1.13.1.patch` lists the same changes as a unified diff
against the source of the tag `v1.13.1` of
https://github.com/ERGO-Code/HiGHS (30 files, 5 of them new). Applied to that
source, it gives the files of `triceratops/`:

```bash
cd HiGHS-1.13.1 && patch -p1 < ../triceratops_vs_highs-1.13.1.patch
```

Build (CMake 3.15 or later, C++11 compiler; tested with GCC 8.5 and 13.3 on
Linux):

```bash
cd triceratops
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build --parallel 8 --target highs highs-bin
```

Only this CMake build of the executable and the C++ library includes the
changes; the Meson build files and the Python interface `highspy` of HiGHS
do not. The executable identifies itself in the log as
`Running HiGHS 1.13.1 (git hash: n/a) + TRICERATOPS`.

The executable is `build/bin/highs`. With the option `breakpoint_file=FILE`
in an options file its primal simplex method uses the block structure
(TRICERATOPS, TRI in the paper); without it, it is the primal simplex
method of HiGHS (lambda-MIP in the paper). TRICERATOPS needs
`presolve=off`, since the breakpoint file refers to the LP as read; with
`presolve=choose`, the default, it switches presolve off with a warning;
`presolve=on` is an error.
New options:

| Option | Meaning |
| --- | --- |
| `breakpoint_file` | breakpoint file of the LP (written by the generator) |
| `simplex_primal_stall_iterations` | switch the bound perturbation on for the non-block columns after this many phase-2 iterations without change of the objective value (0: never) |
| `simplex_primal_correction_strategy` | 0: no bound shift in phase 2; 2: shift violated bounds (HiGHS default) |
| `breakpoint_hull_from_file` | take the lower and upper chains of the blocks from the breakpoint file instead of computing them (not used in the study) |

### Breakpoint file

The breakpoint file tells TRICERATOPS which columns and rows of the LP form
the block of each PWL function. A function f of one variable sigma,
approximated by breakpoints x_1 < ... < x_K, gives the block

```
sum_j f(x_j) lambda_j - tau   = 0     (f row)
sum_j x_j    lambda_j - sigma = 0     (x row)
sum_j        lambda_j         = 1     (convexity row)
lambda_j >= 0
```

The file lists one block after the other, separated by an empty line. Each
block consists of sections: a header line, followed by one column or row
name per line, as in the LP file.

| Header | Names that follow |
| --- | --- |
| `EXTREME LEFT` | the breakpoint column of x_1 |
| `EXTREME LOWER` | the breakpoint columns of the interior vertices of the lower chain of the convex hull of the points (x_j, f(x_j)) |
| `EXTREME UPPER` | the same for the upper chain |
| `EXTREME RIGHT` | the breakpoint column of x_K |
| `REMOVED` | the remaining breakpoint columns (not vertices of the hull) |
| `CONS` | the three rows of the block: f row, x row, convexity row |
| `SIGMA` | the column sigma |
| `TAU` | the column tau |

A section may be empty. TRICERATOPS computes the chains itself from the
matrix, so it uses the first five sections only as the set of breakpoint
columns. The first block of `t_st_rv3_bp10_breakpoints_names.txt`:

```
EXTREME LEFT
ref_NL_IDX_X_COUNT_0_s_0
EXTREME LOWER
ref_NL_IDX_X_COUNT_0_s_1
...
ref_NL_IDX_X_COUNT_0_s_8
EXTREME UPPER
EXTREME RIGHT
ref_NL_IDX_X_COUNT_0_s_9
REMOVED
CONS
c_e_ref_NL_IDX_X_COUNT_0_cons_z_0_
c_e_ref_NL_IDX_X_COUNT_0_x_cons_
c_e_ref_NL_IDX_X_COUNT_0_slack_sum_
SIGMA
t_x1
TAU
ref_NL_IDX_X_COUNT_0_z_0
```

TRICERATOPS checks the file against the LP. If a name is unknown, a column
or row belongs to two blocks, or a block does not have the structure above
(breakpoint columns with cost 0, bounds [0, inf) and entries only in the
rows of their block), it stops with an error in the log. The coefficients
f(x_j) and x_j are taken from the LP, and the breakpoint columns may appear
in the LP in any order.

## Examples

`examples/` contains, for each instance `X` and number of breakpoints `N`,
the LP `t_X_bpN.lp.xz` and the breakpoint file
`t_X_bpN_breakpoints_names.txt.xz` (xz-compressed, about 1.6 GB unpacked),
and the options of TRI (`options_tri.txt`) and lambda-MIP
(`options_lambda.txt`) in the study. `run_example.sh` unpacks one LP and
solves it with both:

```bash
cd examples
./run_example.sh ../triceratops/build/bin/highs tln5 1000
```

```
tri     Optimal           378 iterations  objective 3.0200000000e+00  time 0.05 s
lambda  Optimal           765 iterations  objective 3.0200000000e+00  time 0.34 s
```

Status, iterations and objective value agree with the computational study;
runtimes depend on the machine. `check_examples.py` (Python 3, standard
library only) compares all runs in `runs/` with the results of the study:

```bash
python3 check_examples.py runs ../study/hpc_solve/results_hr_tri_lambda.csv
```

It fails if a model status or an objective value differs and reports
differences in the iteration count, which can depend on compiler and
platform.

The twenty instances come from twenty instance families of the test set,
ten small and ten larger ones; all have an LP at every number of
breakpoints and are solved by all solvers of the study.

| Instance | Rows / columns at 10 BP | Rows / columns at 10,000 BP |
| --- | --- | --- |
| `st_rv3` | 102 / 262 | 102 / 200,062 |
| `ex9_2_3` | 123 / 229 | 123 / 160,069 |
| `pooling_foulds2pq` | 178 / 298 | 178 / 180,118 |
| `rsyn0810m04m` | 1,609 / 758 | 1,609 / 240,518 |
| `kall_congruentcircles_c41` | 157 / 299 | 157 / 220,079 |
| `syn10m04m` | 353 / 418 | 353 / 240,178 |
| `cvxnonsep_nsig20r` | 101 / 280 | 101 / 200,080 |
| `fo9_ar5_1` | 338 / 339 | 338 / 180,159 |
| `nvs11` | 111 / 243 | 111 / 180,063 |
| `o9_ar4_1` | 380 / 353 | 380 / 180,173 |
| `crudeoil_li02` | 1,731 / 969 | 1,731 / 320,649 |
| `portfol_classical050_1` | 304 / 751 | 304 / 500,251 |
| `wastewater04m2` | 287 / 451 | 287 / 300,151 |
| `clay0204m` | 374 / 848 | 374 / 640,208 |
| `tln5` | 430 / 775 | 430 / 550,225 |
| `waterund01` | 558 / 928 | 558 / 630,298 |
| `ball_mk3_30` | 122 / 391 | 122 / 300,091 |
| `pointpack04` | 288 / 591 | 288 / 440,151 |
| `kriging_peaks-full020` | 300 / 783 | 300 / 600,183 |
| `genpooling_lee2` | 755 / 1,056 | 755 / 600,456 |

## Generator

`generator/file_creation/create_benchmark_instances.py` reads a presolved
MINLPLib instance in OSiL format, decomposes its nonlinear expressions into
univariate functions (modules in `generator/pwl-t-rex-old/`, a development
version of PWL-T-Rex), places equidistant breakpoints on the domain of each
function and writes the LP relaxation of the PWL-MIP and the breakpoint
file. The OSiL files of all 700 test instances, presolved as in Braun and
Burlacu (2023, cited in the paper), are in
`generator/file_creation/instances/minlp_presolved.tar.xz`; those of the
twenty examples are already unpacked in `instances/minlp/`. To unpack the
others:

```bash
cd generator/file_creation/instances
tar xJf minlp_presolved.tar.xz -C minlp
```

Python packages: `requirements.txt`, or as a conda environment
`conda env create -f environment.yml`. Generating the LPs needs neither
gurobipy nor a Gurobi licence. For `N` breakpoints per function:

```bash
cd generator/file_creation
OPTS="--num_breakpoints N --save_lp 1 --solve_lp 0 --mip_method 0 --breakpoint_creation_method 1 --scaling 0 --combine_univariate 1"
python create_benchmark_instances.py $OPTS --lp_method 4 t_X.osil
python create_benchmark_instances.py $OPTS --lp_method 8 --breakpoints_folder_name bp_out/ t_X.osil
```

The first call writes the LP to `instances/lp_reformulated/t_X_bpN.lp`, the
second the breakpoint file to `bp_out/t_X_bpN_breakpoints_names.txt` (and
an LP that the study does not use). For `st_rv3` at 10 breakpoints both
files are identical to those in `examples/`.

## License

Code, scripts and option files: MIT license, see `LICENSE`. HiGHS keeps its
own MIT license (`triceratops/LICENSE.txt`).

Instances and results: the OSiL files, the LPs and breakpoint files in
`examples/` (adapted from MINLPLib, https://www.minlplib.org) and the data
files in `study/` are distributed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Details in `LICENSE`.
