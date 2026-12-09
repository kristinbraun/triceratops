import argparse
import json
import os
import re
import time
import create_lp_versions as clp
import sys
sys.path.insert(0, '../pwl-t-rex-old/')

import evaluation_solving as solving
import settings
#import evaluation_statistics as stats
#import MIPRef_osilToOnedim as oto
#import MIPRef_onedimToMIP as otm

#import pyomo.environ as pyo


parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('file', type=str, help='Filename')
parser.add_argument('--epsilon', action='store', type=float, default=1, help='How much error is allowed?')
parser.add_argument(
    "--solver_output",
    action="store",
    type=int,
    default=0,
    help="Print solver output. 0: No, 1: Yes",
)
parser.add_argument(
    "--timelimit",
    action="store",
    type=int,
    default=600,
    help="Timelimit for LPs in seconds",
)

parser.add_argument(
    "--breakpoints_folder_name",
    action="store",
    type=str,
    default="instances/lp_reformulated_only_extreme/",
    help="Folder for breakpoints",
)

parser.add_argument(
    "--lp_method",
    action="store",
    help="Choose methods - 1: Delta, 2: Delta without y, 4: Reformulated, 8: Reformulated only extreme",
    type=int,
    default=15,
)

parser.add_argument(
    "--mip_method",
    action="store",
    help="Choose methods - 1: MIP, 2: SOS",
    type=int,
    default=3,
)

parser.add_argument(
    "--save_lp",
    action="store",
    type=int,
    default=0,
    help="Save LP files. 0: No, 1: Yes",
)

parser.add_argument(
    "--solve_lp",
    action="store",
    type=int,
    default=0,
    help="Solve LP files. 0: No, 1: Yes",
)

parser.add_argument(
    "--breakpoint_creation_method",
    action="store",
    type=int,
    default=0,
    help="Choose breakpoint creation method - 0: error-based breakpoints of PWL-T-Rex (--epsilon), 1: --num_breakpoints equidistant breakpoints. Does not decide whether functions are decomposed, see --combine_univariate",
)

parser.add_argument(
    "--combine_univariate",
    action="store",
    type=int,
    default=0,
    help="0: decompose every nonlinear expression into depth-1 univariate functions, 1: keep univariate functions whole (obtain_1d_representation_chained_functions)",
)

parser.add_argument(
    "--num_breakpoints",
    action="store",
    type=int,
    default=10,
    help="Number of breakpoints",
)

parser.add_argument(
    "--scaling",
    action="store",
    type=int,
    default=0,
    help="Scale each univariate nonlinearity onto [-0.5, 0.5]. 0: No, 1: Yes",
)

args = parser.parse_args()
fn = args.file
eps = args.epsilon
settings.solver_output = args.solver_output != 0
settings.timelimit = args.timelimit
settings.scaling = args.scaling
clp.combine_univariate = args.combine_univariate != 0
breakpoint_creation_method = args.breakpoint_creation_method
num_breakpoints = args.num_breakpoints

lp_model_choice = args.lp_method
solve_extreme = lp_model_choice & 8
solve_reformulated = lp_model_choice & 4
solve_delta_without_y = lp_model_choice & 2
solve_delta = lp_model_choice & 1

mip_model_choice = args.mip_method
solve_sos = mip_model_choice & 2
solve_mip = mip_model_choice & 1



if '.osil' not in fn:
    fn = f'instances/minlp/{fn}.osil'
else:
    fn = f'instances/minlp/{fn}'

if breakpoint_creation_method == 1:
    approximation_tag = f"bp{num_breakpoints}"
else:
    approximation_tag = str(args.epsilon)

instance_name = args.file[:-5] if '.osil' in args.file else args.file
out_file = f"performance/perf_logs/{instance_name}_{approximation_tag}"
breakpoints_file = args.breakpoints_folder_name + instance_name + "_" + approximation_tag + "_breakpoints.json"

#for checking if instances are correct
oned_rep, oned_pyomo = clp.reformulate_minlp_to_1d(fn)
# oned_pyomo.pprint()
#results_oned = solving.solve_and_store_results(oned_pyomo, oned_rep, gur=True)

#mip, mip_pyomo = clp.reformulate_minlp_to_delta_mip(fn, eps)
#results_mip = solving.solve_and_store_results(mip_pyomo, mip, gur=True)
#print(results_oned)

def print_nice(title, result, creation_time):
    print(f"=== {title} ===")
    status = result.get('status')
    print(f"Status    : {status}")

    if status == "INFEASIBLE":
        print("Objective : INFEASIBLE")
        print(f"Time      : {result.get('time'):.5f} (creation time: {creation_time:.5f})")
        print(f"Iterations: {result.get('iterations')}")
    elif status == "TIMELIMIT":
        obj = result.get('objective')
        if obj is not None:
            print(f"Objective : {obj:.5f}")
        else:
            print("Objective : N/A")
        print(f"Time      : {result.get('time'):.5f} (creation time: {creation_time:.5f})")
        print(f"Iterations: {result.get('iterations')}")
        print("Note: Solver reached time limit.")
    else:
        print(f"Objective : {result.get('objective'):.5f}")
        print(f"Time      : {result.get('time'):.5f} (creation time: {creation_time:.5f})")
        print(f"Iterations: {result.get('iterations')}")
    print()

def res_dict(result, instance, eps, method, creation_time):
    ret_dict = {}
    ret_dict["instance"] = instance
    ret_dict["epsilon"] = eps
    ret_dict["method"] = method
    ret_dict["creation_time"] = creation_time
    for key in ["status", "objective", "time", "iterations", "rows", "cols", "nz", "rows_p", "cols_p", "nz_p"]:
        ret_dict[key] = result.get(key)
    return ret_dict


times = {"extreme": 0, "reformulated": 0, "delta": 0, "delta_without_y": 0}

if solve_extreme:
    time_start = time.time()
    lp_reformulated_only_extreme, lp_reformulated_only_extreme_pyomo, breakpoint_counts, breakpoint_info, x_tau_names, _x_sigma_names, block_cons = clp.reformulate_minlp_to_reformulated_lp_only_extreme(fn, eps, store_lp=args.save_lp, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    times["extreme"] = time.time() - time_start
    ht = clp.otl.hull_timing
    print("Hull time: %.6f s, %d blocks, %d breakpoints" % (ht["seconds"], ht["blocks"], ht["breakpoints"]), flush=True)

    breakpoint_info_small = [{'breakpoint_idxs_lower': b["breakpoint_idxs_lower"], 'breakpoint_idxs_upper': b["breakpoint_idxs_upper"], 'breakpoint_names_lower': b["breakpoint_names_lower"], 'breakpoint_names_upper': b["breakpoint_names_upper"], 'removed_breakpoints_tuples': b["removed_breakpoints_tuples"], 'removed_breakpoints_idxs': b["removed_breakpoints_idxs"], 'removed_breakpoints_names': b["removed_breakpoints_names"], 'nl_reformulation_name': b["nl_reformulation_name"], 'var': b["var"]} for b in breakpoint_info]
    if args.save_lp:
        os.makedirs(args.breakpoints_folder_name, exist_ok=True)
        if not (len(breakpoint_info_small) == len(block_cons) == len(x_tau_names)):
            raise RuntimeError(
                "Breakpoint blocks, constraints and tau names differ in length: "
                f"{len(breakpoint_info_small)}, {len(block_cons)}, {len(x_tau_names)}"
            )
        with open(breakpoints_file, "w") as f:
            json.dump(breakpoint_info_small, f, indent=2)
        with open(breakpoints_file.replace(".json", "_names.txt"), "w") as f:
            for b, cons, tau_name in zip(breakpoint_info_small, block_cons, x_tau_names):
                f.write("EXTREME LEFT\n")
                f.write(str(b["breakpoint_names_lower"][0]) + "\n")
                f.write("EXTREME LOWER\n")
                for n in b["breakpoint_names_lower"][1:-1]:
                    f.write(n + "\n")
                f.write("EXTREME UPPER\n")
                for n in b["breakpoint_names_upper"][1:-1]:
                    f.write(n + "\n")
                f.write("EXTREME RIGHT\n")
                f.write(str(b["breakpoint_names_lower"][-1]) + "\n")
                f.write("REMOVED\n")
                for n in b["removed_breakpoints_names"]:
                    f.write(n + "\n")
                f.write("CONS\n")
                for st in cons:
                    f.write(st + "\n")
                f.write("SIGMA\n")
                f.write(b["var"]["name"] + "\n")
                f.write("TAU\n")
                f.write(tau_name + "\n")
                f.write("\n")   


if solve_mip:
    time_start = time.time()
    mip, mip_pyomo = clp.reformulate_minlp_to_delta_mip(fn, eps, store_lp=args.save_lp, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    times["mip"] = time.time() - time_start

if solve_sos:
    time_start = time.time()
    lp_sos, lp_sos_pyomo = clp.reformulate_minlp_to_reformulated_lp_sos(fn, eps, store_lp=args.save_lp, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    times["sos"] = time.time() - time_start

if solve_reformulated:
    time_start = time.time()
    lp_reformulated, lp_reformulated_pyomo = clp.reformulate_minlp_to_reformulated_lp(fn, eps, store_lp=args.save_lp, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    times["reformulated"] = time.time() - time_start

if solve_delta_without_y:
    time_start = time.time()
    lp_without_y, lp_without_y_pyomo = clp.reformulate_minlp_to_delta_lp_without_y(fn, eps, store_lp=args.save_lp, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    times["delta_without_y"] = time.time() - time_start

if solve_delta:
    time_start = time.time()
    lp, lp_pyomo = clp.reformulate_minlp_to_delta_lp(fn, eps, store_lp=args.save_lp, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    times["delta"] = time.time() - time_start

if solve_extreme and args.solve_lp:
    results_lp_reformulated_only_extreme = solving.solve_and_store_results(lp_reformulated_only_extreme_pyomo, lp_reformulated_only_extreme, gur=True)
    with open(out_file+"_ref_extreme.json", "w") as f:
        json.dump(res_dict(results_lp_reformulated_only_extreme, args.file, args.epsilon, "ref_only_extreme", times["extreme"]), f, indent=2)
if solve_mip and args.solve_lp:
    results_mip = solving.solve_and_store_results(mip_pyomo, mip, gur=True)
    with open(out_file+"_mip.json", "w") as f:
        json.dump(res_dict(results_mip, args.file, args.epsilon, "mip", times["mip"]), f, indent=2)
if solve_sos and args.solve_lp:
    results_lp_sos = solving.solve_and_store_results(lp_sos_pyomo, lp_sos, gur=True)
    with open(out_file+"_sos.json", "w") as f:
        json.dump(res_dict(results_lp_sos, args.file, args.epsilon, "sos", times["sos"]), f, indent=2)
if solve_reformulated and args.solve_lp:
    results_lp_reformulated = solving.solve_and_store_results(lp_reformulated_pyomo, lp_reformulated, gur=True)
    with open(out_file+"_ref.json", "w") as f:
        json.dump(res_dict(results_lp_reformulated, args.file, args.epsilon, "ref", times["reformulated"]), f, indent=2)
if solve_delta_without_y and args.solve_lp:
    results_lp_without_y = solving.solve_and_store_results(lp_without_y_pyomo, lp_without_y, gur=True)
    with open(out_file+"_without_y.json", "w") as f:
        json.dump(res_dict(results_lp_without_y, args.file, args.epsilon, "lp_without_y", times["delta_without_y"]), f, indent=2)
if solve_delta and args.solve_lp:
    results_lp = solving.solve_and_store_results(lp_pyomo, lp, gur=True)
    with open(out_file+"_lp.json", "w") as f:
        json.dump(res_dict(results_lp, args.file, args.epsilon, "lp", times["delta"]), f, indent=2)

if solve_extreme and args.solve_lp:
    print_nice("Reformulated LP (only extreme)", results_lp_reformulated_only_extreme, times["extreme"])
if solve_mip and args.solve_lp:
    print_nice("MIP", results_mip, times["mip"])
if solve_sos and args.solve_lp:
    print_nice("Reformulated LP (SOS)", results_lp_sos, times["sos"])
if solve_reformulated and args.solve_lp:
    print_nice("Reformulated LP", results_lp_reformulated, times["reformulated"])
if solve_delta_without_y and args.solve_lp:
    print_nice("Delta-LP without y", results_lp_without_y, times["delta_without_y"])
if solve_delta and args.solve_lp:
    print_nice("Delta-LP", results_lp, times["delta"])