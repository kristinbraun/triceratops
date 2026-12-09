import copy
import os
import sys
import logging
logging.basicConfig(filename='logs/createbench.log', filemode='w', level=logging.DEBUG, format='%(name)s :: %(levelname)s :: %(asctime)s :: %(message)s')

sys.path.insert(0, '../pwl-t-rex-old/')

# When calling methods from pwl-t-rex:
#   method = 5: incremental method is used
#   relax = 0: no relaxation, only approximation
import settings
import MIPRef_osilToOnedim as oto
import MIPRef_onedimToMIP as otm
import LPRef_onedimToLP as otl

import pyomo.environ as pyo



cache_1d_mip = None
cache_1d_lp = None
# 1: keep univariate functions whole (obtain_1d_representation_chained_functions),
# 0: decompose every nonlinear expression to depth 1 (the study uses 1). Set by create_benchmark_instances.py --combine_univariate.
combine_univariate = False


def approximation_tag(epsilon, breakpoint_creation_method, num_breakpoints):
    if breakpoint_creation_method == 1:
        return f"bp{num_breakpoints}"
    return str(epsilon)


def stored_model_path(filename, folder, extension, epsilon, breakpoint_creation_method, num_breakpoints):
    tag = approximation_tag(epsilon, breakpoint_creation_method, num_breakpoints)
    return filename.replace('.osil', '_' + tag + extension).replace('instances/minlp', folder)


def reformulate_minlp_to_1d(filename):
    global cache_1d_mip
    if cache_1d_mip is None:
        cache_1d_mip = oto.obtain_1d_representation(filename)
    oned_rep = cache_1d_mip
    oned_pyomo = oto.create_pyomomodel_from_OSILdata(oned_rep)
    return oned_rep, oned_pyomo

def reformulate_minlp_to_delta_mip(filename, epsilon=.01, store_lp=False, breakpoint_creation_method=0, num_breakpoints=10):
    global cache_1d_mip
    if cache_1d_mip is None:
        cache_1d_mip = oto.obtain_1d_representation(filename, remove_init_integers=False)
    oned_rep = cache_1d_mip
    settings.epsilon = epsilon
    settings.relax = 0
    settings.breakpoint_creation = breakpoint_creation_method
    settings.breakpoint_number = num_breakpoints
    mip, breakpoints, breakpoint_info = otm.obtainMIPfrom1d(oned_rep, method=5)
    mip_pyomo = oto.create_pyomomodel_from_OSILdata(mip)
    
    if store_lp:
        mps_filename = stored_model_path(filename, 'instances/mip_delta_for_comparison', '.mps', epsilon, breakpoint_creation_method, num_breakpoints)
        lp_filename = stored_model_path(filename, 'instances/mip_delta_for_comparison', '.lp', epsilon, breakpoint_creation_method, num_breakpoints)
        #mip_pyomo.write(mps_filename, io_options = {"symbolic_solver_labels":True})
        #logging.debug(f'Writing reformulated file: {mps_filename}')
        mip_pyomo.write(lp_filename, io_options = {"symbolic_solver_labels":True})
        logging.debug(f'Writing reformulated file: {lp_filename}')
    return mip, mip_pyomo

def reformulate_minlp_to_delta_lp(filename, epsilon=.01, store_lp=False, breakpoint_creation_method=0, num_breakpoints=10):
    global cache_1d_lp
    if cache_1d_lp is None:
        cache_1d_lp = oto.obtain_1d_representation_univariate(filename, remove_init_integers=True, combine_univariate_functions=combine_univariate)
    univariate_rep, univariate_variables = cache_1d_lp
    lp, breakpoints, breakpoint_info, x_tau_names, x_sigma_names, block_cons, further_output = otl.obtainLPfrom1d(univariate_rep, univariate_variables, epsilon=epsilon, method=0, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    lp_pyomo = oto.create_pyomomodel_from_OSILdata(lp)

    if store_lp:
        mps_filename = stored_model_path(filename, 'instances/lp_delta', '.mps', epsilon, breakpoint_creation_method, num_breakpoints)
        lp_filename = stored_model_path(filename, 'instances/lp_delta', '.lp', epsilon, breakpoint_creation_method, num_breakpoints)
        #lp_pyomo.write(mps_filename, io_options = {"symbolic_solver_labels":True})
        #logging.debug(f'Writing reformulated file: {mps_filename}')
        lp_pyomo.write(lp_filename, io_options = {"symbolic_solver_labels":True})
        logging.debug(f'Writing reformulated file: {lp_filename}')
    return lp, lp_pyomo

def reformulate_minlp_to_delta_lp_without_y(filename, epsilon=.01, store_lp=False, breakpoint_creation_method=0, num_breakpoints=10):
    global cache_1d_lp
    if cache_1d_lp is None:
        cache_1d_lp = oto.obtain_1d_representation_univariate(filename, remove_init_integers=True, combine_univariate_functions=combine_univariate)
    univariate_rep, univariate_variables = cache_1d_lp
    lp, breakpoints, breakpoint_info, x_tau_names, x_sigma_names, block_cons, further_output = otl.obtainLPfrom1d(univariate_rep, univariate_variables, epsilon=epsilon, method=1, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    lp_pyomo = oto.create_pyomomodel_from_OSILdata(lp)

    if store_lp:
        mps_filename = stored_model_path(filename, 'instances/lp_delta_without_y', '.mps', epsilon, breakpoint_creation_method, num_breakpoints)
        lp_filename = stored_model_path(filename, 'instances/lp_delta_without_y', '.lp', epsilon, breakpoint_creation_method, num_breakpoints)
        #lp_pyomo.write(mps_filename, io_options={"symbolic_solver_labels": True})
        #logging.debug(f'Writing reformulated file: {mps_filename}')
        lp_pyomo.write(lp_filename, io_options={"symbolic_solver_labels": True})
        logging.debug(f'Writing reformulated file: {lp_filename}')
    return lp, lp_pyomo

def load_univariate_representation(filename, remove_init_integers):
    global cache_1d_lp
    if cache_1d_lp is None:
        cache_1d_lp = oto.obtain_1d_representation_univariate(filename, remove_init_integers=remove_init_integers, combine_univariate_functions=combine_univariate)
    univariate_rep, univariate_variables = cache_1d_lp
    if settings.scaling:
        univariate_rep = oto.scale_model(copy.deepcopy(univariate_rep))
        univariate_variables = oto.obtain_univariate_variables(univariate_rep)
    return univariate_rep, univariate_variables


def reformulate_minlp_to_reformulated_lp(filename, epsilon=.01, store_lp=False, breakpoint_creation_method=0, num_breakpoints=10):
    univariate_rep, univariate_variables = load_univariate_representation(filename, remove_init_integers=True)
    lp, breakpoints, breakpoint_info, x_tau_names, x_sigma_names, block_cons, further_output = otl.obtainLPfrom1d(univariate_rep, univariate_variables, epsilon=epsilon, method=2, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    lp_pyomo = oto.create_pyomomodel_from_OSILdata(lp)
    if store_lp:
        folder = 'instances/lp_reformulated_scaling' if settings.scaling else 'instances/lp_reformulated'
        os.makedirs(folder, exist_ok=True)
        mps_filename = stored_model_path(filename, folder, '.mps', epsilon, breakpoint_creation_method, num_breakpoints)
        lp_filename = stored_model_path(filename, folder, '.lp', epsilon, breakpoint_creation_method, num_breakpoints)
        #lp_pyomo.write(mps_filename, io_options={"symbolic_solver_labels": True})
        #logging.debug(f'Writing reformulated file: {mps_filename}')
        lp_pyomo.write(lp_filename, io_options={"symbolic_solver_labels": True})
        logging.debug(f'Writing reformulated file: {lp_filename}')
    return lp, lp_pyomo


def reformulate_minlp_to_reformulated_lp_sos(filename, epsilon=.01, store_lp=False, breakpoint_creation_method=0, num_breakpoints=10):
    global cache_1d_lp
    if cache_1d_lp is None:
        cache_1d_lp = oto.obtain_1d_representation_univariate(filename, remove_init_integers=False, combine_univariate_functions=combine_univariate)
    univariate_rep, univariate_variables = cache_1d_lp
    lp, breakpoints, breakpoint_info, x_tau_names, x_sigma_names, block_cons, further_output = otl.obtainLPfrom1d(univariate_rep, univariate_variables, epsilon=epsilon, method=4, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    lp_pyomo = oto.create_pyomomodel_from_OSILdata(lp)
    new_sos_constraints = further_output["new_sos_constraints"]
    for i, sos_cons in enumerate(new_sos_constraints):
        var_list = [lp_pyomo.component(v) for v in sos_cons]
        def sos_rule(m):
            return var_list

        lp_pyomo.add_component( f'SOS_{i}', pyo.SOSConstraint(rule=sos_rule, sos=2))
    if store_lp:
        mps_filename = stored_model_path(filename, 'instances/lp_reformulated_sos', '.mps', epsilon, breakpoint_creation_method, num_breakpoints)
        lp_filename = stored_model_path(filename, 'instances/lp_reformulated_sos', '.lp', epsilon, breakpoint_creation_method, num_breakpoints)
        #lp_pyomo.write(mps_filename, io_options={"symbolic_solver_labels": True})
        #logging.debug(f'Writing reformulated file: {mps_filename}')
        lp_pyomo.write(lp_filename, io_options={"symbolic_solver_labels": True})
        logging.debug(f'Writing reformulated file: {lp_filename}')
    return lp, lp_pyomo

def reformulate_minlp_to_reformulated_lp_only_extreme(filename, epsilon=.01, store_lp=False, breakpoint_creation_method=0, num_breakpoints=10):
    univariate_rep, univariate_variables = load_univariate_representation(filename, remove_init_integers=True)
    #univariate_standard_form = otl.obtainUnivariateStandardForm(univariate_rep)
    lp, breakpoints, breakpoint_info, x_tau_names, x_sigma_names, block_cons, further_output = otl.obtainLPfrom1d(univariate_rep, univariate_variables, epsilon=epsilon, method=3, breakpoint_creation_method=breakpoint_creation_method, num_breakpoints=num_breakpoints)
    lp_pyomo = oto.create_pyomomodel_from_OSILdata(lp)
    if store_lp:
        folder = 'instances/lp_reformulated_only_extreme_scaling' if settings.scaling else 'instances/lp_reformulated_only_extreme'
        os.makedirs(folder, exist_ok=True)
        lp_filename = stored_model_path(filename, folder, '.lp', epsilon, breakpoint_creation_method, num_breakpoints)
        lp_pyomo.write(lp_filename, io_options={"symbolic_solver_labels": True})
        logging.debug(f'Writing reformulated file: {lp_filename}')
    return lp, lp_pyomo, breakpoints, breakpoint_info, x_tau_names, x_sigma_names, block_cons
