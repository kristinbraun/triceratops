import os
import numpy as np
import pyomo.environ as pyo
import re
from pathlib import Path

import pyomo.opt as popt
import settings


def solve_and_store_results(pyo_model, rep, gur=False):
    if not gur:
        opt = pyo.SolverFactory(
            "scip", executable=settings.scip_executable
        )
    elif gur:
        # imported here so that generating the LPs does not need gurobipy
        from gurobipy import GRB
        opt = pyo.SolverFactory("gurobi_persistent", solver_io="python")
        opt._set_instance(pyo_model)
        opt.options["NumericFocus"] = 2
        opt._lasttime = 0
    opt._sol_tuples = {}
    solving_results = {
        "status": None,
        "objective": None,
        "time": None,
        "iterations": None,
        "lower": None,
        "upper": None,
        "gap": None,
        "objectives": {},
        "time_firstprimal": None,
        "info": None,
    }
    try:

        def my_callback(_, model, where):
            if where == GRB.Callback.MIPSOL:
                p_time = model.cbGet(GRB.Callback.RUNTIME)
                if not hasattr(model, "_firstprimal"):
                    model._firstprimal = p_time

            if where == GRB.Callback.MIPNODE:
                newprimal = model.cbGet(GRB.Callback.MIPNODE_OBJBST)
                newdual = model.cbGet(GRB.Callback.MIPNODE_OBJBND)
                if (
                    not hasattr(model, "_currentprimal")
                    or newprimal != model._currentprimal
                    or not hasattr(model, "_currentdual")
                    or newdual != model._currentdual
                ):
                    p_time = model.cbGet(GRB.Callback.RUNTIME)
                    if p_time - model._lasttime >= 0.1:
                        model._lasttime = p_time
                        model._currentdual = newprimal
                        model._currentdual = newdual
                        model._sol_tuples[p_time] = (newprimal, newdual)

        if gur:
            opt.set_callback(my_callback)
        rn = np.random.randint(1000000000)
        logfile = Path(f"gurobi_run_{rn}.log")
        while os.path.exists(logfile):
            rn = np.random.randint(1000000000)
            logfile = Path(f"gurobi_run_{rn}.log")
        res = opt.solve(
            pyo_model, 
            report_timing=True, 
            tee=settings.solver_output, 
            keepfiles=True, 
            logfile=str(logfile), 
            options={"TimeLimit": settings.timelimit},
        )

        if gur and hasattr(opt, "_firstprimal"):
            solving_results["time_firstprimal"] = opt._firstprimal

        if gur:
            solving_results["objectives"] = opt._sol_tuples
        if gur:
            log = logfile.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"Optimize a model with\s+(\d+)\s+rows,\s+(\d+)\s+columns and\s+(\d+)\s+nonzeros.*", log)
            if m:
                rows, cols, nz = map(int, m.groups())
                solving_results["rows"] = rows
                solving_results["cols"] = cols
                solving_results["nz"] = nz
            else:
                solving_results["rows"] = None
                solving_results["cols"] = None
                solving_results["nz"] = None

            m = re.search(r"Presolved:\s+(\d+)\s+rows,\s+(\d+)\s+columns,\s+(\d+)\s+nonzeros", log)
            if m:
                rows_p, cols_p, nz_p = map(int, m.groups())
                solving_results["rows_p"] = rows_p
                solving_results["cols_p"] = cols_p
                solving_results["nz_p"] = nz_p
            else:
                solving_results["rows_p"] = None
                solving_results["cols_p"] = None
                solving_results["nz_p"] = None

        os.system(f"rm gurobi_run_{rn}.log")

        # Case 1: optimal solution
        if (
            res.solver.termination_condition == popt.TerminationCondition.optimal
            and res.solver.status == popt.SolverStatus.ok
        ):
            solving_results["status"] = "OPTIMAL"
            solving_results["lower"] = res.problem.lower_bound
            solving_results["upper"] = res.problem.upper_bound
            if gur:
                solving_results["iterations"] = int(opt.get_model_attr("IterCount"))
                solving_results["time"] = opt.get_model_attr("Runtime")
                solving_results["objectives"][solving_results["time"]] = (
                    solving_results["upper"],
                    solving_results["lower"],
                )
            else:
                solving_results["time"] = res.solver.time
            solving_results["objective"] = pyo.value(
                pyo_model.component("obj_" + rep.objs[0]["name"])
            )
            solving_results["gap"] = np.abs(
                res.problem.upper_bound - res.problem.lower_bound
            ) / (np.abs(solving_results["objective"]) + 1e-10)
        # Case 2: infeasible
        elif res.solver.termination_condition == popt.TerminationCondition.infeasible:
            solving_results["status"] = "INFEASIBLE"
            if gur:
                solving_results["time"] = opt.get_model_attr("Runtime")
                solving_results["iterations"] = int(opt.get_model_attr("IterCount"))
                solving_results["objectives"][solving_results["time"]] = (
                    solving_results["upper"],
                    solving_results["lower"],
                )
            else:
                solving_results["time"] = res.solver.time
        # Case 3: unbounded
        elif res.solver.termination_condition == popt.TerminationCondition.unbounded:
            solving_results["status"] = "UNBOUNDED"
            if gur:
                solving_results["time"] = opt.get_model_attr("Runtime")
                solving_results["iterations"] = int(opt.get_model_attr("IterCount"))
                solving_results["objectives"][solving_results["time"]] = (
                    solving_results["upper"],
                    solving_results["lower"],
                )
            else:
                solving_results["time"] = res.solver.time
        # Case 4: Timelimit exceeded (must be given in settings.timelimit)
        elif res.solver.termination_condition == popt.TerminationCondition.maxTimeLimit:
            solving_results["lower"] = res.problem.lower_bound
            solving_results["upper"] = res.problem.upper_bound
            solving_results["objective"] = np.nan
            try:
                solving_results["objective"] = pyo.value(
                    pyo_model.component("obj_" + rep.objs[0]["name"])
                )
            except:
                pass
            solving_results["gap"] = np.abs(
                res.problem.upper_bound - res.problem.lower_bound
            ) / (np.abs(solving_results["objective"]) + 1e-10)
            solving_results["status"] = "TIMELIMIT"
            if gur:
                solving_results["time"] = opt.get_model_attr("Runtime")
                solving_results["objectives"][solving_results["time"]] = (
                    solving_results["upper"],
                    solving_results["lower"],
                )
            else:
                solving_results["time"] = res.solver.time
        else:
            solving_results["lower"] = res.problem.lower_bound
            solving_results["upper"] = res.problem.upper_bound
            if gur:
                solving_results["time"] = opt.get_model_attr("Runtime")
                solving_results["objectives"][solving_results["time"]] = (
                    solving_results["upper"],
                    solving_results["lower"],
                )
            else:
                solving_results["time"] = res.solver.time
            solving_results["status"] = "ERROR"
    except Exception as exp:
        # Case: Other error
        solving_results["status"] = "ERROR"
        solving_results["info"] = exp
    
    return solving_results
