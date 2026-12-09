"""Compare example runs of run_example.sh with the computational study.

usage: python check_examples.py RUNS_DIR STUDY_CSV

RUNS_DIR holds one folder INSTANCE_bpN per run_example.sh call (the default
output folder runs/), each with the subfolders tri/ and lambda/ and their
Highs.log. STUDY_CSV is study/hpc_solve/results_hr_tri_lambda.csv. For each
run the script compares the model status, the number of simplex iterations
and the objective value with the row of the study (the latest row if there
are several). It exits with status 1 if a model status differs or an
objective value differs by more than 1e-6 relative to max(1, |objective|),
or if a run has no Highs.log or no row in the study. Differences in the
iteration count are reported but do not fail: they depend on the compiler
and the platform (on the machines we tried they matched).
Needs only the Python standard library.
"""

import csv
import os
import re
import sys

# arm names of the study for the two runs of run_example.sh
ARMS = {"tri": "with_noperturb_update_default", "lambda": "without_update_default"}
OBJ_TOL = 1e-6


def read_log(path):
    """Model status, simplex iterations and objective value from a Highs.log."""
    status = iterations = objective = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if status is None and re.match(r"^Model status\s*:", line):
                status = line.split(":", 1)[1].strip()
            elif iterations is None and line.startswith("Simplex   iterations"):
                iterations = int(line.split()[-1])
            elif objective is None and line.startswith("Objective value"):
                objective = float(line.split()[-1])
    return status, iterations, objective


def read_study(path):
    """Latest row per (instance, breakpoints, arm) of the study CSV."""
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["instance"], int(row["breakpoints"]), row["arm"])
            if key not in rows or row["time"] >= rows[key]["time"]:
                rows[key] = row
    return rows


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    runs_dir, study_csv = sys.argv[1], sys.argv[2]
    study = read_study(study_csv)
    failed = checked = iter_diff = 0
    for name in sorted(os.listdir(runs_dir)):
        m = re.fullmatch(r"(.+)_bp(\d+)", name)
        if not m or not os.path.isdir(os.path.join(runs_dir, name)):
            continue
        instance, bp = "t_" + m.group(1), int(m.group(2))
        for run, arm in ARMS.items():
            log = os.path.join(runs_dir, name, run, "Highs.log")
            ref = study.get((instance, bp, arm))
            if not os.path.isfile(log) or ref is None:
                print("FAIL %-40s %-6s %s" % (name, run, "no Highs.log" if ref else "not in the study"))
                failed += 1
                continue
            status, iterations, objective = read_log(log)
            ref_obj = float(ref["objective"]) if ref["objective"] else None
            problems = []
            if status != ref["model_status"]:
                problems.append("status %s, study %s" % (status, ref["model_status"]))
            elif ref_obj is not None and (objective is None or
                                          abs(objective - ref_obj) > OBJ_TOL * max(1.0, abs(ref_obj))):
                problems.append("objective %s, study %s" % (objective, ref["objective"]))
            note = ""
            if iterations is not None and ref["iterations"] and iterations != int(ref["iterations"]):
                note = "  (iterations %d, study %s)" % (iterations, ref["iterations"])
                iter_diff += 1
            checked += 1
            if problems:
                failed += 1
                print("FAIL %-40s %-6s %s%s" % (name, run, "; ".join(problems), note))
            else:
                print("ok   %-40s %-6s %-10s %8s iterations%s" % (name, run, status, iterations, note))
    print("%d runs checked, %d failed, %d with a different iteration count" % (checked, failed, iter_diff))
    sys.exit(1 if failed or not checked else 0)


if __name__ == "__main__":
    main()
