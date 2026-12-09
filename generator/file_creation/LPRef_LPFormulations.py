import numpy as np

def classical_incremental_method_relaxation(
    child,
    breakpoints,
    f_breakpoints,
    add_name,
    cur_idx,
    bias_varidx,
    bias_considx,
):
    x = child
    n = len(breakpoints) - 1
    deltas = [
        {"name": add_name + "_delta_" + str(i), "lb": 0, "ub": 1, "type": "C"}
        for i in range(n)
    ]
    n_delta = bias_varidx
    y = [
        {"name": add_name + "_y_" + str(i), "lb": 0, "ub": 1, "type": "C"}
        for i in range(n - 1)
    ]
    n_y = bias_varidx + n

    new_vars = deltas + y
    new_cons = []
    new_lins = []

    # \bar x_0 + \sum_{k=1}^K \delta_k (\bar x _k - \bar x _{k-1}) &= x
    new_cons += [
        {
            "name": add_name + "_x_cons",
            "lb": -1 * breakpoints[0],
            "ub": -1 * breakpoints[0],
        }
    ]
    for i in range(0, n):
        new_lins += [(bias_considx, n_delta + i, breakpoints[i + 1] - breakpoints[i])]
    new_lins += [(bias_considx, x.idx, -1)]

    # f(\bar x _0) + \sum_{k=1}^K \delta_k(f(\bar x _k) - f(\bar x _{k-1})) &\leq z
    # \bar x _ 0 is done after the function call
    for i in range(0, n):
        new_lins += [(cur_idx, n_delta + i, f_breakpoints[i + 1] - f_breakpoints[i])]

    for i in range(n - 1):
        new_cons += [
            {
                "name": add_name + "_delta_" + str(i) + "_y_" + str(i),
                "lb": 0,
                "ub": np.inf,
            }
        ]
        new_lins += [(bias_considx + len(new_cons) - 1, n_delta + i, 1)]
        new_lins += [(bias_considx + len(new_cons) - 1, n_y + i, -1)]
        new_cons += [
            {
                "name": add_name + "_delta_" + str(i + 1) + "_y_" + str(i),
                "lb": 0,
                "ub": np.inf,
            }
        ]
        new_lins += [(bias_considx + len(new_cons) - 1, n_delta + i + 1, -1)]
        new_lins += [(bias_considx + len(new_cons) - 1, n_y + i, 1)]

    
    return new_vars, new_cons, new_lins


def classical_incremental_method_relaxation_without_y(
        child,
        breakpoints,
        f_breakpoints,
        add_name,
        cur_idx,
        bias_varidx,
        bias_considx,
):
    x = child
    n = len(breakpoints) - 1
    deltas = [
        {"name": add_name + "_delta_" + str(i), "lb": 0, "ub": 1, "type": "C"}
        for i in range(n)
    ]
    n_delta = bias_varidx
    new_vars = deltas
    new_cons = []
    new_lins = []

    # \bar x_0 + \sum_{k=1}^K \delta_k (\bar x _k - \bar x _{k-1}) &= x
    new_cons += [
        {
            "name": add_name + "_x_cons",
            "lb": -1 * breakpoints[0],
            "ub": -1 * breakpoints[0],
        }
    ]
    for i in range(0, n):
        new_lins += [(bias_considx, n_delta + i, breakpoints[i + 1] - breakpoints[i])]
    new_lins += [(bias_considx, x.idx, -1)]

    # f(\bar x _0) + \sum_{k=1}^K \delta_k(f(\bar x _k) - f(\bar x _{k-1})) &\leq z
    # \bar x _ 0 is done after the function call
    for i in range(0, n):
        new_lins += [(cur_idx, n_delta + i, f_breakpoints[i + 1] - f_breakpoints[i])]

    for i in range(n - 1):
        new_cons += [
            {
                "name": add_name + "_delta_" + str(i) + "_y_" + str(i),
                "lb": 0,
                "ub": np.inf,
            }
        ]
        new_lins += [(bias_considx + len(new_cons) - 1, n_delta + i, 1)]
        new_lins += [(bias_considx + len(new_cons) - 1, n_delta + i + 1, -1)]
    return new_vars, new_cons, new_lins


def reformulation_with_all_breakpoints(
        child,
        breakpoints,
        f_breakpoints,
        add_name,
        cur_idx,
        bias_varidx,
        bias_considx,
):
    x = child
    n = len(breakpoints)
    slacks = [
        {"name": add_name + "_s_" + str(i), "lb": 0, "ub": np.inf, "type": "C"}
        for i in range(n)
    ]
    n_slack = bias_varidx
    new_vars = slacks
    new_cons = []
    new_lins = []

    # - x + \sum_{k=0}^K (\s_k \bar x _k) &= 0 (problem:general_ref2 (b))
    new_cons += [
        {
            "name": add_name + "_x_cons",
            "lb": 0,
            "ub": 0,
        }
    ]
    for i in range(0, n):
        new_lins += [(bias_considx, n_slack + i, breakpoints[i])]
    new_lins += [(bias_considx, x.idx, -1)]

    # \sum_{k=0}^K (\s_k f(\bar x _k)) = z (problem:general_f_ref2 (a))
    for i in range(0, n):
        new_lins += [(cur_idx, n_slack + i, f_breakpoints[i])]

    # \sum_{k=0}^K s_k = 1 (problem:general_f_ref2 (c))
    new_cons += [
        {
            "name": add_name + "_slack_sum",
            "lb": 1,
            "ub": 1,
        }
    ]
    for i in range(0, n):
        new_lins += [(bias_considx + len(new_cons) - 1, n_slack + i, 1)]

    # (problem:general_f_ref2 (d)) is not implemented (probably not needed)
    return new_vars, new_cons, new_lins