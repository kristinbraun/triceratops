import copy
import sys
import time
import numpy as np
sys.path.insert(0, '../pwl-t-rex-old/')

import datastructure_nonlinearTree as nltree
import MIPRef_osilToOnedim as oto
import MIPRef_linearRelaxation as linrelax
import LPRef_LPFormulations as lprep

# Time spent in convex_hull, summed over all blocks of one generator call
# (lp_method 8). create_benchmark_instances.py prints it as "Hull time".
hull_timing = {"seconds": 0.0, "blocks": 0, "breakpoints": 0}


# (a - o) x (b - o)
def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points):
    idx = range(len(points))
    points_zip = list(zip(points, idx))
    points_zip = sorted(points_zip) # assume x-coordinates are unique
    lower, upper = [], []
    for p, idx in points_zip:
        while len(lower) >= 2 and cross(lower[-2][0], lower[-1][0], p) <= 0:
            lower.pop()
        lower.append((p, idx))
    for p, idx in reversed(points_zip):
        while len(upper) >= 2 and cross(upper[-2][0], upper[-1][0], p) <= 0:
            upper.pop()
        upper.append((p, idx))
    removed_breakpoints = set(points_zip) - (set(lower) | set(upper))
    removed_breakpoints = list(removed_breakpoints)
    res = {}
    res["breakpoints"] = [p[0] for p in lower[:-1] + upper[:-1]]
    res["breakpoint_idxs"] = [p[1] for p in lower[:-1] + upper[:-1]]
    res["removed_breakpoints"] = [p[0] for p in removed_breakpoints]
    res["removed_breakpoint_idxs"] = [p[1] for p in removed_breakpoints]
    res["breakpoints_lower"] = [p[0] for p in lower]
    res["breakpoint_idxs_lower"] = [p[1] for p in lower]
    upper = list(reversed(upper))
    res["breakpoints_upper"] = [p[0] for p in upper]
    res["breakpoint_idxs_upper"] = [p[1] for p in upper]
    return res


def obtainUnivariateStandardForm(univariate_rep, univariate_variables):
    univariate_standard_vars = univariate_rep.vars
    univariate_standard_objs = univariate_rep.objs
    univariate_standard_cons = univariate_rep.cons
    univariate_standard_lincons = univariate_rep.lincons
    univariate_standard_quadcons = univariate_rep.quadcons
    univariate_standard_nonlinearexprs = univariate_rep.nonlinearexprs
    univariate_standard_univariateexprs = {}

    for lin in univariate_rep.lincons:
        cons_idx = lin[0]
        var_idx = lin[1]
        coef = lin[2]

        if cons_idx in univariate_rep.univariateexprs.keys():
            univariate_standard_univariateexprs[cons_idx] = {'var': univariate_standard_vars[var_idx], 'operation': univariate_rep.univariateexprs[cons_idx]['operation'], 'child': univariate_standard_vars[univariate_rep.univariateexprs[cons_idx]['child'].idx]}

    return oto.OSILDataUnivariate(univariate_standard_vars, univariate_standard_objs, univariate_standard_cons, univariate_standard_lincons, univariate_standard_quadcons, univariate_standard_nonlinearexprs, univariate_standard_univariateexprs)


def require_finite_approximation(univariate_rep, childvar, breakpoints, y):
    bounds_finite = (
        childvar is not None
        and np.isfinite(childvar.lb)
        and np.isfinite(childvar.ub)
    )
    values_finite = np.all(np.isfinite(breakpoints)) and np.all(np.isfinite(y))
    if bounds_finite and values_finite:
        return
    var_name = "unknown"
    if childvar is not None and hasattr(childvar, "idx"):
        var_name = univariate_rep.vars[childvar.idx]["name"]
    lb = None if childvar is None else childvar.lb
    ub = None if childvar is None else childvar.ub
    raise ValueError(
        f"Nonlinear argument {var_name} is not finitely bounded or its breakpoints are not finite: [{lb}, {ub}]"
    )


# univariate_rep: OSILDataUnivariate
# epsilon: Approximation error
# method: 0: classical incremental method, 1: classical incremental method without y
#         2: reformulation with all breakpoints, 3: reformulation with only extreme breakpoints
def obtainLPfrom1d(univariate_rep, univariate_variables, epsilon=1, method=0, breakpoint_creation_method=0, num_breakpoints=10):
    breakpoints_list = []
    breakpoint_info = []
    x_tau_names = []
    x_sigma_names = []
    block_cons = []
    for value in univariate_variables.values():
        x_sigma_names.append(univariate_rep.vars[value.idx]["name"])
    additional_cons = []
    additional_vars = []
    old_cons = []
    for c in univariate_rep.cons:
        old_cons += [copy.copy(c)]
    additional_lins = []
    add_name = "ref"
    bias_varidx = len(univariate_rep.vars)
    bias_considx = len(univariate_rep.cons)

    test_nls = []

    new_sos_constraints = []

    n = len(univariate_rep.nonlinearexprs)
    for j in range(len(univariate_rep.nonlinearexprs)):
        progress = round(j / n * 100)
        progress_bar = "[" + "=" * (progress // 2) + " " * (50 - progress // 2) + "]"
        print(f"\rReformulating: {progress_bar} {progress}%", end="")
        nl = univariate_rep.nonlinearexprs[j]
        coef = 1
        add_name_nl = (
            (add_name + "_NL_IDX_" + str(nl["expression"].nl_idx) + "_COUNT_" + str(j))
            if nl["expression"].nl_idx != -1
            else (add_name + "_NL_IDX_X_COUNT_" + str(j))
        )
        if "coef" in nl:
            coef = nl["coef"]
        if nl["expression"].operation is None:
            if isinstance(nl["expression"], nltree.Variable):
                additional_lins += [
                    (nl["idx"], nl["expression"].idx, nl["expression"].coef * coef)
                ]
            elif isinstance(nl["expression"], nltree.Number):
                old_cons[nl["idx"]]["lb"] -= nl["expression"].value * coef
                old_cons[nl["idx"]]["ub"] -= nl["expression"].value * coef
        elif nl["expression"].operation.symbol == "sum" and all(
            isinstance(c, (nltree.Variable, nltree.Number)) for c in nl["expression"].children
        ):
            for c in nl["expression"].children:
                if isinstance(c, nltree.Variable):
                    additional_lins += [(nl["idx"], c.idx, c.coef * coef)]
                elif isinstance(c, nltree.Number):
                    old_cons[nl["idx"]]["lb"] -= c.value * coef
                    old_cons[nl["idx"]]["ub"] -= c.value * coef
                else:
                    assert False  # This should never happen!
        else:
            block_cons.append([])
            # find breakpoints
            if breakpoint_creation_method == 0:
                f = nltree.get_pyomo_expression(nl["expression"].operation)
                f = nl["expression"].operation
                childvar = nl["expression"].children[0]
                x_low = childvar.lb
                x_up = childvar.ub
                (
                    breakpoints,
                    y,
                    errors_low,
                    errors_up,
                    m_vals,
                    t_vals,
                ) = linrelax.find_breakpoints(f, x_low, x_up, epsilon)


            elif breakpoint_creation_method == 1:

                def create_expression(expr):
                    if isinstance(expr, nltree.Variable):
                        return expr, lambda x: expr.coef * x
                    elif isinstance(expr, nltree.Number):
                        return None, lambda x: expr.value
                    else:
                        op = nltree.get_pyomo_expression(expr.operation)
                        children_expressions = [
                            create_expression(c) for c in expr.children
                        ]
                        # Evaluate children at x first, so operators like
                        # mullt always receive values, never functions.
                        ret1 = None
                        for (c, _) in children_expressions:
                            if c is not None:
                                ret1 = c
                                break
                        ret2 = lambda x: op(
                            [child(x) for _, child in children_expressions]
                        )
                        return ret1, ret2
                    
                childvar, f = create_expression(nl["expression"])
                # f evaluates every variable leaf at the same x, so the function
                # must have a single argument (also for combined univariate functions)
                leaf_idxs = oto.leaf_variable_indices(nl["expression"])
                if len(leaf_idxs) != 1:
                    raise RuntimeError(f"Nonlinearity {add_name_nl} is not univariate: variables {sorted(leaf_idxs)}")

                x_low = childvar.lb
                x_up = childvar.ub
                breakpoints = np.linspace(x_low, x_up, num=num_breakpoints, endpoint=True)
                y = np.zeros(num_breakpoints)
                for i in range(num_breakpoints):
                    y[i] = f(breakpoints[i])
                breakpoints, y, m_vals, t_vals = linrelax.perturb_breakpoints(breakpoints, y)
                errors_low = np.zeros(num_breakpoints)
                errors_up = np.zeros(num_breakpoints)

            require_finite_approximation(univariate_rep, childvar, breakpoints, y)

            # call methods with cur_idx = idx of new constraint
            cur_idx = bias_considx
            ref_lb = 0
            ref_ub = 0

            removed_breakpoints_names = []
            removed_breakpoints_tuples = []
            removed_breakpoints_idxs = []
            breakpoint_tuples = list(zip(breakpoints, y))
            breakpoint_idxs = list(range(len(breakpoints)))
            breakpoint_names = [add_name_nl + '_s_' + str(i) for i in breakpoint_idxs]
            breakpoint_names_lower = []
            breakpoint_names_upper = []
            breakpoint_idxs_lower = []
            breakpoint_idxs_upper = []
            breakpoints_lower = []
            breakpoints_upper = []
            if method == 0:
                f = lprep.classical_incremental_method_relaxation
            elif method == 1:
                f = lprep.classical_incremental_method_relaxation_without_y
            elif method == 2:
                f = lprep.reformulation_with_all_breakpoints
            elif method == 3:
                # manipulate breakpoints to get convex hull
                hull_start = time.perf_counter()
                res_dict = convex_hull(breakpoint_tuples)
                hull_timing["seconds"] += time.perf_counter() - hull_start
                hull_timing["blocks"] += 1
                hull_timing["breakpoints"] += len(breakpoint_tuples)
                breakpoint_tuples = res_dict["breakpoints"]
                breakpoint_idxs = res_dict["breakpoint_idxs"]
                removed_breakpoints_tuples = res_dict["removed_breakpoints"]
                removed_breakpoints_idxs = res_dict["removed_breakpoint_idxs"]
                breakpoints = [p[0] for p in breakpoint_tuples]
                y = [p[1] for p in breakpoint_tuples]
                breakpoint_names = [add_name_nl + '_s_' + str(i) for i in breakpoint_idxs]
                removed_breakpoints_names = [add_name_nl + '_s_' + str(i) for i in removed_breakpoints_idxs]
                f = lprep.reformulation_with_all_breakpoints

                breakpoints_lower = res_dict["breakpoints_lower"]
                breakpoint_idxs_lower = res_dict["breakpoint_idxs_lower"]
                breakpoints_upper = res_dict["breakpoints_upper"]
                breakpoint_idxs_upper = res_dict["breakpoint_idxs_upper"]
                breakpoint_names_lower = [add_name_nl + '_s_' + str(i) for i in breakpoint_idxs_lower]
                breakpoint_names_upper = [add_name_nl + '_s_' + str(i) for i in breakpoint_idxs_upper]

                f = lprep.reformulation_with_all_breakpoints

            elif method == 4:
                f = lprep.reformulation_with_all_breakpoints

            # TODO: return interesting stuff about breakpoints
            breakpoint_info += [
                {
                    "breakpoints": breakpoints,
                    "breakpoint_tuples": breakpoint_tuples,
                    "breakpoint_idxs": breakpoint_idxs,
                    "breakpoint_names": breakpoint_names,
                    "breakpoints_lower": breakpoints_lower,
                    "breakpoint_idxs_lower": breakpoint_idxs_lower,
                    "breakpoints_upper": breakpoints_upper,
                    "breakpoint_idxs_upper": breakpoint_idxs_upper,
                    "breakpoint_names_lower": breakpoint_names_lower,
                    "breakpoint_names_upper": breakpoint_names_upper,
                    "removed_breakpoints_tuples": removed_breakpoints_tuples,
                    "removed_breakpoints_idxs": removed_breakpoints_idxs,
                    "removed_breakpoints_names": removed_breakpoints_names,
                    "nl": nl["expression"],
                    "var": univariate_rep.vars[childvar.idx],
                    "nl_reformulation_name": add_name_nl,
                }
            ]

            breakpoints_list += [(len(breakpoints), x_up - x_low)]

            new_vars, new_cons, new_lins = f(
                        childvar,
                        breakpoints,
                        y,
                        add_name_nl,
                        cur_idx,
                        bias_varidx,
                        bias_considx + 1,
                    )
            if method == 0 or method == 1:
                ref_lb -= y[0]
                ref_ub -= y[0]

            if method == 4:
                sos_cons = [n["name"] for n in new_vars]
                new_sos_constraints += [sos_cons]

            # create new variable z
            n_z = bias_varidx + len(new_vars)
            new_vars += [
                    {
                        "name": add_name_nl + "_z_" + str(j),
                        "lb": -np.inf,
                        "ub": np.inf,
                        "type": "C",
                    }
                ]
            x_tau_names.append(add_name_nl + "_z_" + str(j))
            # add z to cur_idx (nl['idx'])
            new_lins += [(nl["idx"], n_z, 1)]
            # create new constraint for REF(nl) [ + eps ] - z = 0
            new_cons = [
                    {
                        "name": add_name_nl + "_cons_z_" + str(j),
                        "lb": ref_lb,
                        "ub": ref_ub,
                    }
            ] + new_cons
            new_lins += [(cur_idx, n_z, -1)]


            additional_vars += new_vars
            additional_cons += new_cons
            additional_lins += new_lins

            bias_varidx += len(new_vars)
            bias_considx += len(new_cons)
            for cons in new_cons:
                block_cons[-1].append("c_e_"+cons["name"]+"_")

    print()
    ret_model = oto.OSILData(
        univariate_rep.vars + additional_vars,
        univariate_rep.objs,
        old_cons + additional_cons,
        univariate_rep.lincons + additional_lins,
        univariate_rep.quadcons,
        [],
    )

    further_output = {}
    further_output["new_sos_constraints"] = new_sos_constraints
    return ret_model, breakpoints_list, breakpoint_info, x_tau_names, x_sigma_names, block_cons, further_output
