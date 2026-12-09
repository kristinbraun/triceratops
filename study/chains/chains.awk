# One line per block: instance bp n_lower_inner n_upper_inner n_removed
function emit() { if (inblk) print inst, bp, nl, nu, nr }
FNR == 1 { emit(); inblk = 0
  f = FILENAME; sub(/.*\//, "", f); sub(/_breakpoints_names\.txt$/, "", f)
  bp = f; sub(/.*_bp/, "", bp); inst = f; sub(/_bp[0-9]+$/, "", inst) }
/^EXTREME LEFT$/ { emit(); inblk = 1; nl = 0; nu = 0; nr = 0; sec = "L"; next }
/^EXTREME LOWER$/ { sec = "lo"; next }
/^EXTREME UPPER$/ { sec = "up"; next }
/^EXTREME RIGHT$/ { sec = "R"; next }
/^REMOVED$/ { sec = "rm"; next }
/^(CONS|SIGMA|TAU)$/ { sec = "x"; next }
/^$/ { next }
{ if (sec == "lo") nl++; else if (sec == "up") nu++; else if (sec == "rm") nr++ }
END { emit() }
