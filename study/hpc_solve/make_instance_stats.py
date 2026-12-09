"""Descriptive statistics of the LPs of the test set, one row per run (instance, B).

Two steps:

1. ``scan`` (Python 3.6 or later, standard library only). For every run of the
   test list it streams
     - the LP  LP_DIR/<stem>_bp<B>.lp  (CPLEX LP format written by Pyomo)
     - the breakpoint file  BP_DIR/<stem>_bp<B>_breakpoints_names.txt
   and writes one CSV row per run. For B = 10 and 100 it also cross-checks
   the breakpoint file against <stem>_bp<B>_breakpoints.json if present.

       python3 make_instance_stats.py scan --lp_dir LP_DIR --bp_dir BP_DIR \
           --tests test_instances_fix.txt --out instance_stats_raw_noscale.csv --procs 16

2. ``finish``. Reads the raw CSV, drops the excluded run (t_sfacloc2_2_80,
   10000), adds the MINLPLib family and the flag of the runs no HiGHS-based
   solver can read (plots/common.py, load()), and writes common.INSTANCE_STATS
   next to this script (instance_stats_noscale.csv for the study of the paper):

       python make_instance_stats.py finish --raw instance_stats_raw_noscale.csv

   Applied to instance_stats_raw_noscale.csv, this step gives
   instance_stats_noscale.csv exactly.

LP file (Pyomo writer): objective, then ``s.t.``, then ``bounds``, then ``end``.
  rows     = lines ending in ':' between ``s.t.`` and ``bounds`` (constraint names)
  nonzeros = term lines (starting with '+' or '-') between ``s.t.`` and
             ``bounds``, i.e. nonzeros of the constraint matrix without the
             objective
  cols     = lines of the ``bounds`` section (Pyomo writes one bound line for
             every variable, free ones as ``-inf <= x <= +inf``). For B = 10
             this is checked against the distinct variable names in objective
             and constraints (column cols_check).
  Any further section (binary, general, ...) is recorded in lp_sections.

Block file: one block per nonlinear function, blocks separated by blank lines.
Inside a block the marker lines open sections, every name up to the next
marker belongs to that section (checked against the JSON, which stores the
indices of the lower and upper convex hull and the removed indices):
  EXTREME LEFT   first breakpoint
  EXTREME LOWER  interior breakpoints on the lower convex hull
  EXTREME UPPER  interior breakpoints on the upper convex hull
  EXTREME RIGHT  last breakpoint
  REMOVED        breakpoints on neither hull (non-extreme)
  CONS           rows of the block
  SIGMA          argument variable x of the function
  TAU            function value variable z
Block (lambda) columns = union of the five breakpoint sections; extreme
breakpoints = union of the four EXTREME sections.

Shared arguments: SIGMA is the column of the scaled argument
(``t_x36_scaled_998``, an affine copy of ``t_x36`` with its own row). Two
counts are kept: by SIGMA column, and by the underlying variable (SIGMA with
the suffix ``_scaled_<n>`` removed, columns orig_*). The underlying variable is
classified by its name (arg_*_blocks, see arg_class).
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time

# set from --lp_dir and --bp_dir by scan()
LP_DIR = None
BP_DIR = None

MARKERS = ("EXTREME LEFT", "EXTREME LOWER", "EXTREME UPPER", "EXTREME RIGHT",
           "REMOVED", "CONS", "SIGMA", "TAU")
EXTREME = MARKERS[:4]
LAMBDA_RE = re.compile(r"^ref_NL_IDX_X_COUNT_(\d+)_s_(\d+)$")
SCALED_RE = re.compile(r"_scaled_\d+$")
JSON_CHECK_MAX_B = 100

FIELDS = [
    "instance", "breakpoints", "lp_ok", "rows", "cols", "nonzeros", "lp_sections", "lp_lambda_cols",
    "cols_check", "names_ok", "k", "block_ids_hash", "block_cols", "block_cols_min", "block_cols_max",
    "blocks_bp_ne_B", "extreme", "removed", "blocks_all_extreme", "block_rows", "sigma_distinct",
    "sigma_shared_blocks", "sigma_shared_groups", "sigma_max_group", "orig_distinct",
    "orig_shared_blocks", "orig_shared_groups", "orig_max_group", "arg_model_blocks", "arg_art_nl_blocks",
    "arg_art_sq_blocks", "arg_other_blocks", "tau_distinct", "names_issues",
    "json_check", "seconds",
]


# ---------------------------------------------------------------- LP file
def scan_lp(path, full_check):
    """Stream the LP; return dict with rows, cols, nonzeros, sections and
    the number of lambda columns (bounds lines named ref_NL_..._s_<j>)."""
    rows = nnz = cols = lam = 0
    sections = []
    state = "obj"
    names = set() if full_check else None
    bound_names = set() if full_check else None
    with open(path, "rb") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if state == "st":
                c = s[0:1]
                if c == b"+" or c == b"-":
                    nnz += 1
                    if full_check:
                        names.add(s.split()[-1])
                elif s.endswith(b":"):
                    rows += 1
                elif s == b"bounds":
                    state = "bounds"
                continue
            if state == "bounds":
                if b"<=" in s or s.endswith(b"free") or b">=" in s:
                    cols += 1
                    tok = s.split()
                    name = tok[2] if len(tok) == 5 else tok[0]
                    if name.startswith(b"ref_NL_IDX_X_COUNT_") and b"_s_" in name:
                        lam += 1
                    if full_check:
                        bound_names.add(name)
                    continue
                state = "other"
            if state == "obj":
                if s == b"s.t.":
                    state = "st"
                elif full_check and (s[0:1] == b"+" or s[0:1] == b"-"):
                    names.add(s.split()[-1])
                continue
            # any line after bounds other than "end" (e.g. a binary section);
            # keep at most 10 distinct ones
            if s != b"end" and len(sections) < 10:
                sections.append(s.decode(errors="replace")[:30])
    out = {"rows": rows, "cols": cols, "nonzeros": nnz, "lp_lambda_cols": lam,
           "lp_sections": "|".join(sorted(set(sections)))}
    if full_check:
        out["cols_check"] = "ok" if names <= bound_names and len(bound_names) == cols else \
            "terms=%d bounds=%d" % (len(names), len(bound_names))
    else:
        out["cols_check"] = ""
    return out


# ---------------------------------------------------------------- block file
def iter_blocks(path, issues):
    block = None
    sec = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                if block is not None:
                    yield block
                block, sec = None, None
                continue
            if block is None:
                block = collections.defaultdict(list)
            if s in MARKERS:
                sec = s
                block[sec]  # create the section, also if empty
                continue
            if sec is None:
                issues["name_before_marker"] += 1
                sec = "NONE"
            block[sec].append(s)
    if block is not None:
        yield block


def arg_class(base):
    """Origin of an argument variable (name without _scaled_<n>):
    model  = variable of the MINLPLib model (t_x.., t_b.., t_i.., t_objvar)
    art_nl = auxiliary variable of the expression decomposition
             (art_NL_IDX_X_COUNT_<n>_var<m>)
    art_sq = auxiliary variable of the decomposition of products into squares
             (art_sq_X__p_var<n>)"""
    if base.startswith("t_"):
        return "model"
    if base.startswith("art_NL_IDX_X_COUNT_"):
        return "art_nl"
    if base.startswith("art_sq_"):
        return "art_sq"
    return "other"


def scan_names(path, B):
    issues = collections.Counter()
    k = 0
    ids = []
    block_cols = []
    extreme = removed = all_ext = block_rows = 0
    sigma = collections.Counter()
    orig = collections.Counter()
    tau = set()
    argcls = collections.Counter()
    per_block = {}
    for blk in iter_blocks(path, issues):
        k += 1
        ext = set()
        for m in EXTREME:
            ext.update(blk.get(m, []))
        rem = set(blk.get("REMOVED", []))
        if ext & rem:
            issues["extreme_and_removed"] += 1
        lam = ext | rem
        bid = None
        for n in lam:
            m = LAMBDA_RE.match(n)
            if m is None:
                issues["non_lambda_name"] += 1
                continue
            if bid is None:
                bid = int(m.group(1))
            elif int(m.group(1)) != bid:
                issues["mixed_block_ids"] += 1
        ids.append(-1 if bid is None else bid)
        block_cols.append(len(lam))
        extreme += len(ext)
        removed += len(rem)
        if not rem:
            all_ext += 1
        block_rows += len(blk.get("CONS", []))
        sg = blk.get("SIGMA", [])
        if len(sg) != 1:
            issues["sigma_count_%d" % len(sg)] += 1
        for x in sg:
            sigma[x] += 1
            base = SCALED_RE.sub("", x)
            orig[base] += 1
            argcls[arg_class(base)] += 1
        tau.update(blk.get("TAU", []))
        if bid is not None:
            per_block["ref_NL_IDX_X_COUNT_%d" % bid] = (len(ext), len(rem))
    shared = [c for c in sigma.values() if c > 1]
    oshared = [c for c in orig.values() if c > 1]
    h = hashlib.md5(",".join(map(str, sorted(ids))).encode()).hexdigest()[:12]
    out = {
        "k": k, "block_ids_hash": h, "block_cols": sum(block_cols),
        "block_cols_min": min(block_cols) if block_cols else 0,
        "block_cols_max": max(block_cols) if block_cols else 0,
        "blocks_bp_ne_B": sum(1 for c in block_cols if c != B),
        "extreme": extreme, "removed": removed, "blocks_all_extreme": all_ext,
        "block_rows": block_rows,
        "sigma_distinct": len(sigma), "sigma_shared_blocks": sum(shared),
        "sigma_shared_groups": len(shared), "sigma_max_group": max(sigma.values()) if sigma else 0,
        "orig_distinct": len(orig), "orig_shared_blocks": sum(oshared),
        "orig_shared_groups": len(oshared), "orig_max_group": max(orig.values()) if orig else 0,
        "arg_model_blocks": argcls["model"], "arg_art_nl_blocks": argcls["art_nl"],
        "arg_art_sq_blocks": argcls["art_sq"], "arg_other_blocks": argcls["other"],
        "tau_distinct": len(tau),
        "names_issues": ";".join("%s=%d" % kv for kv in sorted(issues.items())),
    }
    return out, per_block


def json_check(path, per_block):
    """Compare (extreme, removed) per block with the JSON: extreme = indices of
    the lower or upper hull, removed = removed indices."""
    with open(path) as f:
        data = json.load(f)
    bad = 0
    for b in data:
        e = len(set(b["breakpoint_idxs_lower"]) | set(b["breakpoint_idxs_upper"]))
        r = len(b["removed_breakpoints_idxs"])
        if per_block.get(b["nl_reformulation_name"]) != (e, r):
            bad += 1
    if len(data) != len(per_block):
        return "blocks json=%d names=%d bad=%d" % (len(data), len(per_block), bad)
    return "ok" if bad == 0 else "bad=%d" % bad


def scan_run(arg):
    stem, B = arg
    t0 = time.time()
    row = {"instance": stem, "breakpoints": B}
    lp = os.path.join(LP_DIR, "%s_bp%d.lp" % (stem, B))
    nm = os.path.join(BP_DIR, "%s_bp%d_breakpoints_names.txt" % (stem, B))
    js = os.path.join(BP_DIR, "%s_bp%d_breakpoints.json" % (stem, B))
    try:
        row.update(scan_lp(lp, full_check=(B == 10)))
        row["lp_ok"] = 1
    except Exception as e:  # missing or unreadable file: keep the row, flag it
        row["lp_ok"] = 0
        row["lp_sections"] = "ERROR %s" % type(e).__name__
    try:
        out, per_block = scan_names(nm, B)
        row.update(out)
        row["names_ok"] = 1
        if B <= JSON_CHECK_MAX_B:
            try:
                row["json_check"] = json_check(js, per_block)
            except Exception as e:
                row["json_check"] = "ERROR %s" % type(e).__name__
    except Exception as e:
        row["names_ok"] = 0
        row["names_issues"] = "ERROR %s" % type(e).__name__
    row["seconds"] = round(time.time() - t0, 1)
    return row


def set_dirs(lp_dir, bp_dir):
    global LP_DIR, BP_DIR
    LP_DIR, BP_DIR = lp_dir, bp_dir


def scan(args):
    import csv
    import multiprocessing
    runs = []
    with open(args.tests) as f:
        for line in f:
            if line.strip():
                a, b = line.split()
                runs.append((a.replace(".osil", ""), int(b)))
    runs = sorted(set(runs))
    if args.limit:
        runs = runs[:args.limit]
    # largest files first, so that the pool is not left waiting at the end
    runs.sort(key=lambda r: -r[1])
    done = 0
    with open(args.out, "w") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS)
        w.writeheader()
        # the workers get the folders through the initializer, which also
        # works where they are spawned instead of forked (Windows, macOS)
        pool = multiprocessing.Pool(args.procs, initializer=set_dirs,
                                    initargs=(args.lp_dir, args.bp_dir))
        for row in pool.imap_unordered(scan_run, runs):
            w.writerow(row)
            fo.flush()
            done += 1
            if done % 100 == 0:
                print("%d/%d" % (done, len(runs)), flush=True)
        pool.close()
        pool.join()


# ---------------------------------------------------------------- local part
EXCLUDED_RUNS = {("t_sfacloc2_2_80", 10000)}
# family = leading letters of the stem without "t_"; exceptions where the
# leading letters are not a meaningful name
FAMILY_EXCEPTIONS = {"p": "p_ball", "ball": "ball_mk", "waterno": "waterno2", "t": "t1000"}


def family(stem):
    s = stem[2:] if stem.startswith("t_") else stem
    m = re.match(r"[a-z]+", s)
    fam = m.group(0) if m else s
    return FAMILY_EXCEPTIONS.get(fam, fam)


def finish(args):
    import pandas as pd
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "plots"))
    import common as c

    raw = pd.read_csv(args.raw, dtype={"block_ids_hash": str})
    keys = c.test_keys()
    df = keys.merge(raw, on=["instance", "breakpoints"], how="left")
    if df["lp_ok"].isna().any():
        print("runs of the test set missing from the raw file:", df["lp_ok"].isna().sum())
    df["family"] = df["instance"].map(family)
    c.load(verbose=False)
    unreadable = pd.MultiIndex.from_frame(df[["instance", "breakpoints"]]).isin(list(c.UNREADABLE))
    df["highs_unreadable"] = unreadable.astype(int)
    df["block_col_share"] = df["block_cols"] / df["cols"]
    df["extreme_share"] = df["extreme"] / df["block_cols"]
    df["block_row_share"] = df["block_rows"] / df["rows"]
    cols = ["instance", "family", "breakpoints", "highs_unreadable"] + \
        [x for x in FIELDS if x not in ("instance", "breakpoints")] + \
        ["block_col_share", "extreme_share", "block_row_share"]
    df = df[cols].sort_values(["instance", "breakpoints"])
    out = c.INSTANCE_STATS
    df.to_csv(out, index=False)
    print("wrote %s: %d runs, %d instances, %d unreadable for HiGHS"
          % (out, len(df), df["instance"].nunique(), df["highs_unreadable"].sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("scan")
    s.add_argument("--tests", required=True, help="test list, lines '<instance>.osil <breakpoints>' as in test_instances_fix.txt")
    s.add_argument("--lp_dir", required=True, help="folder of the LP files")
    s.add_argument("--bp_dir", required=True, help="folder of the breakpoint files")
    s.add_argument("--out", default="instance_stats_raw.csv")
    s.add_argument("--procs", type=int, default=8)
    s.add_argument("--limit", type=int, default=0, help="only the first N runs (testing)")
    f = sub.add_parser("finish")
    f.add_argument("--raw", default="instance_stats_raw.csv")
    a = p.parse_args()
    if a.cmd == "scan":
        scan(a)
    elif a.cmd == "finish":
        finish(a)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
