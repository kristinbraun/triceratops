#!/usr/bin/env python
"""Solve one LP with Gurobi defaults and append a result row.

Threads and the time limit are pinned. Algorithm, presolve and pricing stay
at Gurobi's defaults, so the run is the commercial solver as it ships.
"""

import csv
import datetime
import fcntl
import os
import sys

import gurobipy as gp


STATUS_NAME = {
    gp.GRB.OPTIMAL: "Optimal",
    gp.GRB.INFEASIBLE: "Infeasible",
    gp.GRB.INF_OR_UNBD: "Unknown",
    gp.GRB.UNBOUNDED: "Unbounded",
    gp.GRB.TIME_LIMIT: "Time limit",
    gp.GRB.NUMERIC: "Solve error",
    gp.GRB.SUBOPTIMAL: "Unknown",
    gp.GRB.INTERRUPTED: "Unknown",
    gp.GRB.ITERATION_LIMIT: "Unknown",
}

HEADER = [
    "instance",
    "breakpoints",
    "arm",
    "model_status",
    "objective",
    "iterations",
    "runtime",
    "exit_code",
    "time",
    "du_ph1",
    "du_ph2",
    "pr_ph1",
    "pr_ph2",
    "taboo_exits",
    "dual_cleanups",
    "dual_refines",
]


def append_row(csv_path, row):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "a+", newline="") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0, os.SEEK_END)
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(HEADER)
        writer.writerow(row)
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_UN)


def main():
    stem, bp, lp_path, out_dir, csv_path = sys.argv[1:6]
    arm = sys.argv[6] if len(sys.argv) > 6 else "gurobi"
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(out_dir)
    status = objective = iterations = runtime = ""
    exit_code = 1
    try:
        model = gp.read(lp_path)
        model.Params.Threads = 1
        model.Params.TimeLimit = 3600
        model.Params.LogToConsole = 0
        model.Params.LogFile = "gurobi.log"
        model.optimize()
        status = STATUS_NAME.get(model.Status, "Unknown")
        iterations = str(int(model.IterCount))
        runtime = "%.6f" % model.Runtime
        if model.SolCount:
            objective = "%.16g" % model.ObjVal
        exit_code = 0 if status in ("Optimal", "Infeasible") else 1
    except gp.GurobiError as error:
        print("Gurobi error: %s" % error, file=sys.stderr)
        status = ""
        exit_code = 1
    written_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    row = [
        stem,
        bp,
        arm,
        status,
        objective,
        iterations if iterations else "0",
        runtime,
        str(exit_code),
        written_at,
        "0",
        "0",
        "0",
        "0",
        "0",
        "0",
        "0",
    ]
    with open("summary.txt", "w") as handle:
        handle.write("\t".join(HEADER) + "\n")
        handle.write("\t".join(row) + "\n")
    append_row(csv_path, row)
    try:
        os.remove("gurobi.log")
    except OSError:
        pass
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
