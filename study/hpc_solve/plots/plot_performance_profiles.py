"""Performance profiles (Dolan and More 2002) of runtime and iterations.

Writes to figures/, each comparison as a 2x2 grid with one panel per
breakpoint count:

- profile_runtime_main: TRICERATOPS against lambda-MIP, both with the
  same options (common.MAIN_ARMS)
- profile_iterations_main: simplex iterations, the same arms
- profile_runtime_perturbation: TRICERATOPS with and without bound
  perturbation (common.PERTURBATION_ARMS)
- profile_runtime_shift: TRICERATOPS without perturbation, with and without
  the phase-2 bound shifting (common.SHIFT_ARMS)

and each once more with suffix _hard on the runs on which the slowest of
the compared arms needs at least 1 s (common.hard); the iteration profile
uses the subset of the runtime profile of the same arms.

rho(tau) is the share of runs of the test set that an arm solves within
tau times the best value of the compared arms. Unsolved runs (time limit,
failure) never enter rho, so the right end of a curve is the share solved.
"""

import matplotlib.pyplot as plt

import common as c

# largest tau per figure; beyond it no curve of the figure changes much
TAU_MAX = {"profile_runtime_main": 100.0, "profile_iterations_main": 10.0,
           "profile_runtime_perturbation": 100.0, "profile_runtime_shift": 100.0}
TAU_MAX.update({name + c.HARD_SUFFIX: tau for name, tau in TAU_MAX.items()})
XLABEL = {"time_eff": r"factor $\tau$ of the best runtime",
          "iterations_eff": r"factor $\tau$ of the fewest simplex iterations"}


def draw_profile(ax, table, arms, tau_max):
    ratios = c.performance_ratios(table[list(arms)])
    for arm in arms:
        taus, shares = c.profile_curve(ratios[arm], len(table), tau_max)
        ax.step(taus, shares, where="post", **c.line_style(arm, markers=False))
    ax.set_xscale("log", base=10)
    ax.set_xlim(1.0, tau_max)
    ax.set_ylim(0.0, 1.0)


def profile_by_breakpoints(data, arms, column, name):
    table = c.wide(data, column)
    fig, axes = plt.subplots(2, 2, figsize=(c.TEXT_WIDTH, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, b in zip(axes.flat, c.BREAKPOINTS):
        part = table.xs(b, level="breakpoints")
        draw_profile(ax, part, arms, TAU_MAX[name])
        ax.set_title("%s (%d runs)" % (c.breakpoint_title(b), len(part)))
    for ax in axes[:, 0]:
        ax.set_ylabel(r"share of runs $\rho(\tau)$")
    for ax in axes[1, :]:
        ax.set_xlabel(XLABEL[column])
    c.fig_legend(fig, axes[0, 0])
    c.save(fig, name)


def main():
    c.setup_style()
    data = c.highs_runs(c.load(arms=[arm for arm in c.PRIMAL_ARMS if arm in c.ARMS]))

    def arms_only(arms):
        return data[data["arm"].isin(arms)]

    for subset, arms, column, name in (
        (arms_only(c.MAIN_ARMS), c.MAIN_ARMS, "time_eff", "profile_runtime_main"),
        (arms_only(c.MAIN_ARMS), c.MAIN_ARMS, "iterations_eff", "profile_iterations_main"),
        (arms_only(c.PERTURBATION_ARMS), c.PERTURBATION_ARMS, "time_eff", "profile_runtime_perturbation"),
        (arms_only(c.SHIFT_ARMS), c.SHIFT_ARMS, "time_eff", "profile_runtime_shift"),
    ):
        if not c.has_arms(arms):
            continue
        profile_by_breakpoints(subset, arms, column, name)
        hard = c.restrict(subset, c.hard(subset, arms))
        profile_by_breakpoints(hard, arms, column, name + c.HARD_SUFFIX)


if __name__ == "__main__":
    main()
