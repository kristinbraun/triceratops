#!/bin/bash
# Solve one example LP with TRICERATOPS (TRI) and with lambda-MIP (lambda),
# using the options of the computational study.
#
# usage: run_example.sh HIGHS INSTANCE BREAKPOINTS [OUTDIR]
#   HIGHS        path to the TRICERATOPS build of HiGHS (build/bin/highs)
#   INSTANCE     instance name as in README.md, e.g. st_rv3
#   BREAKPOINTS  10, 100, 1000 or 10000
#   OUTDIR       working directory for the runs (default: runs/INSTANCE_bpN)
#
# The LP and the breakpoint file are unpacked from the .xz files of this
# directory. Each run writes options.txt, Highs.log and out.txt into
# OUTDIR/tri and OUTDIR/lambda; the script prints status, iterations,
# objective value and HiGHS run time of both runs.
set -e
HIGHS=${1:?path to highs}
HIGHS=$(cd "$(dirname "$HIGHS")" && pwd)/$(basename "$HIGHS")
INST=${2:?instance}
BP=${3:?number of breakpoints}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(mkdir -p "${4:-runs/${INST}_bp${BP}}" && cd "${4:-runs/${INST}_bp${BP}}" && pwd)
STEM=t_${INST}_bp${BP}
for f in "$STEM.lp" "${STEM}_breakpoints_names.txt"; do
    [ -f "$OUT/$f" ] || xz -dc "$HERE/$f.xz" > "$OUT/$f"
done
for arm in tri lambda; do
    mkdir -p "$OUT/$arm"
    cd "$OUT/$arm"
    cp "$HERE/options_$arm.txt" options.txt
    if [ $arm = tri ]; then
        echo "breakpoint_file=$OUT/${STEM}_breakpoints_names.txt" >> options.txt
    fi
    rm -f Highs.log out.txt  # HiGHS appends to an existing Highs.log
    "$HIGHS" --model_file "$OUT/$STEM.lp" --options_file options.txt > out.txt 2>&1 || true
    printf '%-7s %-10s %10s iterations  objective %s  time %s s\n' "$arm" \
        "$(grep -m1 '^Model status *:' Highs.log | sed 's/.*: *//')" \
        "$(grep -m1 '^Simplex   iterations' Highs.log | awk '{print $NF}')" \
        "$(grep -m1 '^Objective value' Highs.log | awk '{print $NF}')" \
        "$(grep -m1 '^HiGHS run time' Highs.log | awk '{print $NF}')"
done
