// TRICERATOPS: new file, not part of HiGHS 1.13.1
#include "lp_data/HighsLp.h"
#include "lp_data/HighsStatus.h"

namespace Custom {

HighsStatus readBreakpointsFile(const std::string& filename,
                             const HighsOptions& options, HighsLp& lp);

// Lower and upper chain of every block from its breakpoint columns
// (PWLBlock::bp_cols) and their x and f coefficients in lp.a_matrix_: order
// by increasing x (checked in O(n), sorted only if the check fails), then
// Andrew's monotone chain. Logs the time and compares the chains with those
// of the breakpoint file. With use_chains, sets the chains, the removed
// columns, col_block_type_/col_block_idx_ and the block descriptors in lp;
// otherwise (breakpoint_hull_from_file) it only measures. Called at the start
// of the run clock (Highs::optimizeModel), so the time is part of the run time.
HighsStatus computeBlockHulls(const HighsOptions& options, HighsLp& lp,
                              const bool use_chains);

}