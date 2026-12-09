// TRICERATOPS: new file, not part of HiGHS 1.13.1
#include <algorithm>
#include <chrono>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <string>

#include "HConfig.h"
#include "custom/CReadBreakpoints.h"

namespace Custom {

namespace {

// Removes everything readBreakpointsFile sets in lp, so that a failed read
// leaves the LP without block structure.
void clearBlockData(HighsLp& lp) {
  lp.pwl_blocks_.clear();
  lp.nonblock_variables_.clear();
  lp.nonblock_logicals_.clear();
  lp.block_logicals_.clear();
  lp.col_block_type_.clear();
  lp.col_block_idx_.clear();
  lp.use_blocks_ = false;
}

enum class Section { kNone, kLeft, kLower, kUpper, kRight, kRemoved, kCons,
                     kSigma, kTau };

}  // namespace

// Format of the breakpoint file (written by the generator): one block per
// PWL function, blocks separated by one or more empty lines. A block consists
// of the sections
//   EXTREME LEFT, EXTREME LOWER, EXTREME UPPER, EXTREME RIGHT, REMOVED
//     names of the breakpoint (lambda) columns of the block: the first
//     breakpoint, the interior vertices of the lower and of the upper chain
//     of the convex hull, the last breakpoint, and the remaining breakpoints;
//   CONS
//     names of the three rows of the block in the order: f row
//     (sum f(x_j) lambda_j - tau = 0), x row (sum x_j lambda_j - sigma = 0),
//     convexity row (sum lambda_j = 1);
//   SIGMA, TAU
//     name of the argument column sigma and of the function value column tau.
// Each section header is followed by one name per line; a section may be
// empty. Names refer to the column and row names of the LP. Unless
// breakpoint_hull_from_file is set, only the set of breakpoint columns is
// used and the chains are recomputed from the matrix (computeBlockHulls).
// The structure is checked against the LP: an error is reported in the log
// and leaves the LP without block structure.
HighsStatus readBreakpointsFile(const std::string& filename,
                             const HighsOptions& options, HighsLp& lp) {
  const HighsLogOptions& log_options = options.log_options;
  clearBlockData(lp);
  auto fail = [&](const std::string& message) {
    highsLogUser(log_options, HighsLogType::kError,
                 "readBreakpointsFile: %s\n", message.c_str());
    clearBlockData(lp);
    return HighsStatus::kError;
  };
  auto in_line = [](const std::string& name, const HighsInt line_num) {
    return "\"" + name + "\" in line " + std::to_string(line_num);
  };

  const HighsInt num_col = lp.num_col_;
  const HighsInt num_row = lp.num_row_;
  if ((HighsInt)lp.col_names_.size() != num_col ||
      (HighsInt)lp.row_names_.size() != num_row)
    return fail("the LP has no names for all columns and rows, which are "
                "needed to match the file");

  std::ifstream in_file(filename);
  if (in_file.fail())
    return fail("cannot open readable file \"" + filename + "\"");

  std::unordered_map<std::string, HighsInt> name_to_index;
  std::unordered_map<std::string, HighsInt> row_to_index;
  std::set<HighsInt> nonblock_idx;
  std::set<HighsInt> nonblock_idx_log;
  std::set<HighsInt> block_idx_log;
  // Block that a breakpoint column (a block row) belongs to, -1 for none
  std::vector<HighsInt> col_owner(num_col, -1);
  std::vector<HighsInt> row_owner(num_row, -1);

  for (HighsInt i = 0; i < num_col; ++i) {
    name_to_index[lp.col_names_[i]] = i;
    nonblock_idx.insert(i);
    lp.col_block_type_.push_back(VariableType::cNonblock);
    lp.col_block_idx_.push_back(-1);
  }
  for (HighsInt i = 0; i < num_row; ++i) {
    row_to_index[lp.row_names_[i]] = i;
    nonblock_idx_log.insert(i + num_col);
    lp.col_block_type_.push_back(VariableType::cNonblockConstrVar);
    lp.col_block_idx_.push_back(-1);
  }

  const std::map<std::string, Section> headers = {
      {"EXTREME LEFT", Section::kLeft},   {"EXTREME LOWER", Section::kLower},
      {"EXTREME UPPER", Section::kUpper}, {"EXTREME RIGHT", Section::kRight},
      {"REMOVED", Section::kRemoved},     {"CONS", Section::kCons},
      {"SIGMA", Section::kSigma},         {"TAU", Section::kTau}};

  std::string line;
  HighsInt line_num = 0;
  PWLBlock* block = nullptr;  // block being read, nullptr between blocks
  HighsInt b = -1;            // its index
  Section section = Section::kNone;

  while (std::getline(in_file, line)) {
    line_num++;
    if (!line.empty() && line.back() == '\r') line.pop_back();

    // Empty lines end a block; several in a row count as one
    if (line.empty()) {
      if (block) block->status = BlockStatus::cInitialized;
      block = nullptr;
      section = Section::kNone;
      continue;
    }

    auto header = headers.find(line);
    if (header != headers.end()) {
      if (!block) {
        lp.pwl_blocks_.emplace_back();
        block = &lp.pwl_blocks_.back();
        b = (HighsInt)lp.pwl_blocks_.size() - 1;
      }
      section = header->second;
      continue;
    }
    if (section == Section::kNone)
      return fail(in_line(line, line_num) + " is not in a section");

    if (section == Section::kCons) {
      auto it = row_to_index.find(line);
      if (it == row_to_index.end())
        return fail("unknown row name " + in_line(line, line_num));
      const HighsInt iRow = it->second;
      if (row_owner[iRow] >= 0)
        return fail("row " + in_line(line, line_num) +
                    " belongs to more than one block");
      row_owner[iRow] = b;
      block->cons_indices.emplace_back(iRow);
      nonblock_idx_log.erase(iRow + num_col);
      block_idx_log.insert(iRow + num_col);
      lp.col_block_type_[iRow + num_col] = VariableType::cBlockConstrVar;
      continue;
    }

    auto it = name_to_index.find(line);
    if (it == name_to_index.end())
      return fail("unknown column name " + in_line(line, line_num));
    const HighsInt iCol = it->second;

    if (section == Section::kSigma || section == Section::kTau) {
      HighsInt& index =
          section == Section::kSigma ? block->sigma_index : block->tau_index;
      if (index >= 0)
        return fail("second SIGMA or TAU column " + in_line(line, line_num));
      index = iCol;
      continue;
    }

    // Breakpoint column
    if (col_owner[iCol] >= 0 && col_owner[iCol] != b)
      return fail("column " + in_line(line, line_num) +
                  " belongs to more than one block");
    if (col_owner[iCol] < 0) block->bp_cols.push_back(iCol);
    col_owner[iCol] = b;
    nonblock_idx.erase(iCol);
    if (section == Section::kRemoved) {
      block->removed_indices.emplace_back(iCol);
      lp.col_block_type_[iCol] = VariableType::cRemoved;
      lp.col_block_idx_[iCol] = -2;
      continue;
    }
    lp.col_block_type_[iCol] = VariableType::cExtreme;
    lp.col_block_idx_[iCol] = b;
    if (section != Section::kUpper)
      block->extreme_indices_lower.emplace_back(iCol);
    if (section != Section::kLower)
      block->extreme_indices_upper.emplace_back(iCol);
  }
  if (block) block->status = BlockStatus::cInitialized;
  if (lp.pwl_blocks_.empty())
    return fail("no block in \"" + filename + "\"");

  // Check every block against the LP. The block pricing assumes that the
  // breakpoint columns have cost 0, bounds [0, inf) and entries only in the
  // three rows of their block, with the same entry in the convexity row.
  lp.ensureColwise();
  const HighsSparseMatrix& a = lp.a_matrix_;
  for (HighsInt k = 0; k < (HighsInt)lp.pwl_blocks_.size(); k++) {
    PWLBlock& blk = lp.pwl_blocks_[k];
    const std::string where =
        "block " + std::to_string(k + 1) +
        (blk.bp_cols.empty()
             ? std::string()
             : " (column " + lp.col_names_[blk.bp_cols.front()] + ")");
    if (blk.bp_cols.size() < 2)
      return fail(where + " has fewer than two breakpoint columns");
    if (blk.cons_indices.size() != 3)
      return fail(where + " does not have exactly three CONS rows");
    if (blk.sigma_index < 0 || blk.tau_index < 0)
      return fail(where + " lacks its SIGMA or TAU column");
    if (blk.sigma_index == blk.tau_index || col_owner[blk.sigma_index] >= 0 ||
        col_owner[blk.tau_index] >= 0)
      return fail(where + ": SIGMA and TAU must be two columns that are not "
                  "breakpoint columns");
    const HighsInt f_row = blk.cons_indices[0];
    const HighsInt x_row = blk.cons_indices[1];
    const HighsInt c_row = blk.cons_indices[2];
    if (blk.get_coef(a, blk.tau_index, f_row) == 0.0 ||
        blk.get_coef(a, blk.sigma_index, x_row) == 0.0)
      return fail(where + ": TAU must have an entry in the first CONS row "
                  "and SIGMA in the second");
    double c_coef = 0.0;
    for (HighsInt iCol : blk.bp_cols) {
      const std::string col = "breakpoint column " + lp.col_names_[iCol] +
                              " of block " + std::to_string(k + 1);
      if (lp.col_cost_[iCol] != 0.0) return fail(col + " has a nonzero cost");
      if (lp.col_lower_[iCol] != 0.0 ||
          lp.col_upper_[iCol] < options.infinite_bound)
        return fail(col + " does not have the bounds [0, inf)");
      for (HighsInt iEl = a.start_[iCol]; iEl < a.start_[iCol + 1]; iEl++) {
        const HighsInt iRow = a.index_[iEl];
        if (iRow != f_row && iRow != x_row && iRow != c_row)
          return fail(col + " has an entry outside the CONS rows of its "
                      "block");
      }
      const double coef = blk.get_coef(a, iCol, c_row);
      if (coef == 0.0 || (c_coef != 0.0 && coef != c_coef))
        return fail(col + " does not have the same nonzero entry in the "
                    "third CONS row as the other columns of its block");
      c_coef = coef;
    }
    if (options.breakpoint_hull_from_file &&
        (blk.extreme_indices_lower.size() < 2 ||
         blk.extreme_indices_upper.size() < 2 ||
         blk.extreme_indices_lower.front() !=
             blk.extreme_indices_upper.front() ||
         blk.extreme_indices_lower.back() != blk.extreme_indices_upper.back()))
      return fail(where + ": the chains of the file must start and end at "
                  "the same two columns");
  }

  lp.use_blocks_ = true;
  std::vector<HighsInt> tmp(nonblock_idx.begin(), nonblock_idx.end());
  std::vector<HighsInt> tmp_log(nonblock_idx_log.begin(), nonblock_idx_log.end());
  std::vector<HighsInt> tmp_log_block(block_idx_log.begin(), block_idx_log.end());
  lp.nonblock_variables_ = tmp;
  lp.nonblock_logicals_ = tmp_log;
  lp.block_logicals_ = tmp_log_block;

  // Unless the chains are taken from the file, computeBlockHulls sets the
  // chains and the block descriptors at the start of the run clock.
  if (!options.breakpoint_hull_from_file) return HighsStatus::kOk;

  for (PWLBlock& blk : lp.pwl_blocks_) {
    blk.set_r_val(lp.a_matrix_);
    blk.set_inc(lp.a_matrix_);
    blk.set_coef(lp.a_matrix_);
  }

  return HighsStatus::kOk;
}

HighsStatus computeBlockHulls(const HighsOptions& options, HighsLp& lp,
                              const bool use_chains) {
  using Clock = std::chrono::steady_clock;
  const HighsInt num_block = (HighsInt)lp.pwl_blocks_.size();
  HighsInt num_bp = 0;
  HighsInt num_scattered = 0;  // columns not contiguous: sorted by index
  HighsInt num_reversed = 0;   // given in decreasing x: reversed, O(n)
  HighsInt num_merged = 0;     // several increasing runs: merged
  HighsInt max_runs = 1;       // most increasing runs in one block
  HighsInt num_equal_x = 0;    // two breakpoints with the same x

  // 1. Order. The breakpoints of a PWL function are given in increasing x
  // and the generator writes the lambda columns of a block in this order.
  // HiGHS numbers the columns of an LP file by first appearance, and a
  // column whose f (or x) coefficient is zero is missing from the f (x) row,
  // so in index order the block is a few increasing runs: the columns with
  // f != 0, then those with f = 0 and x != 0, then any with both zero. Place
  // the columns by index (O(n) when they are contiguous), read x and f from
  // the matrix HiGHS has read, split into maximal runs of increasing x in
  // O(n) and merge the r runs pairwise (natural merge sort, O(n log r), so
  // linear for a bounded number of runs; correct for any order). Ties in x
  // are ordered by f, as convex_hull() in the generator does.
  std::vector<std::vector<HighsInt>> cols(num_block);
  std::vector<std::vector<double>> xs(num_block), fs(num_block);
  const auto order_start = Clock::now();
  for (HighsInt b = 0; b < num_block; b++) {
    PWLBlock& block = lp.pwl_blocks_[b];
    std::vector<HighsInt>& col = cols[b];
    const HighsInt n = (HighsInt)block.bp_cols.size();
    num_bp += n;
    bool by_index = n > 0;
    if (by_index) {
      const auto mm =
          std::minmax_element(block.bp_cols.begin(), block.bp_cols.end());
      const HighsInt lo = *mm.first;
      by_index = *mm.second - lo + 1 == n;
      if (by_index) {
        col.assign(n, -1);
        for (HighsInt c : block.bp_cols) {
          if (col[c - lo] >= 0) {
            by_index = false;
            break;
          }
          col[c - lo] = c;
        }
      }
    }
    if (!by_index) {
      col = block.bp_cols;
      std::sort(col.begin(), col.end());
      num_scattered++;
    }
    std::vector<double>& x = xs[b];
    std::vector<double>& f = fs[b];
    x.resize(n);
    f.resize(n);
    for (HighsInt k = 0; k < n; k++) {
      f[k] = block.get_coef(lp.a_matrix_, col[k], block.cons_indices[0]);
      x[k] = block.get_coef(lp.a_matrix_, col[k], block.cons_indices[1]);
    }
    // Maximal runs of strictly increasing x
    std::vector<HighsInt> bound{0};
    bool decreasing = n > 1;
    for (HighsInt k = 1; k < n; k++) {
      if (!(x[k - 1] < x[k])) bound.push_back(k);
      if (!(x[k - 1] > x[k])) decreasing = false;
    }
    bound.push_back(n);
    const HighsInt runs = (HighsInt)bound.size() - 1;
    if (runs <= 1) continue;
    if (decreasing) {
      std::reverse(col.begin(), col.end());
      std::reverse(x.begin(), x.end());
      std::reverse(f.begin(), f.end());
      num_reversed++;
      continue;
    }
    num_merged++;
    max_runs = std::max(max_runs, runs);
    std::vector<HighsInt> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    auto less = [&](HighsInt i, HighsInt j) {
      return x[i] < x[j] || (x[i] == x[j] && f[i] < f[j]);
    };
    // Every run is strictly increasing in x, hence sorted for less, as the
    // merge of two runs requires.
    while (bound.size() > 2) {
      std::vector<HighsInt> next{0};
      for (size_t r = 0; r + 1 < bound.size(); r += 2) {
        if (r + 2 < bound.size()) {
          std::inplace_merge(perm.begin() + bound[r], perm.begin() + bound[r + 1],
                             perm.begin() + bound[r + 2], less);
          next.push_back(bound[r + 2]);
        } else {
          next.push_back(bound[r + 1]);
        }
      }
      bound.swap(next);
    }
    std::vector<HighsInt> col2(n);
    std::vector<double> x2(n), f2(n);
    for (HighsInt k = 0; k < n; k++) {
      col2[k] = col[perm[k]];
      x2[k] = x[perm[k]];
      f2[k] = f[perm[k]];
    }
    col.swap(col2);
    x.swap(x2);
    f.swap(f2);
    for (HighsInt k = 0; k + 1 < n; k++)
      if (x[k] == x[k + 1]) {
        num_equal_x++;
        break;
      }
  }
  const double order_time =
      std::chrono::duration<double>(Clock::now() - order_start).count();

  // 2. Lower and upper chain by Andrew's monotone chain, both in increasing
  // x; collinear points are dropped (cross <= 0), as in the generator. The
  // chains hold positions in cols[b].
  std::vector<std::vector<HighsInt>> lower(num_block), upper(num_block);
  const auto chain_start = Clock::now();
  for (HighsInt b = 0; b < num_block; b++) {
    const std::vector<double>& x = xs[b];
    const std::vector<double>& f = fs[b];
    const HighsInt n = (HighsInt)x.size();
    auto cross = [&](HighsInt o, HighsInt a, HighsInt c) {
      return (x[a] - x[o]) * (f[c] - f[o]) - (f[a] - f[o]) * (x[c] - x[o]);
    };
    std::vector<HighsInt>& lo = lower[b];
    lo.reserve(n);
    for (HighsInt k = 0; k < n; k++) {
      while (lo.size() >= 2 && cross(lo[lo.size() - 2], lo.back(), k) <= 0)
        lo.pop_back();
      lo.push_back(k);
    }
    std::vector<HighsInt>& up = upper[b];
    up.reserve(n);
    for (HighsInt k = n; k-- > 0;) {
      while (up.size() >= 2 && cross(up[up.size() - 2], up.back(), k) <= 0)
        up.pop_back();
      up.push_back(k);
    }
    std::reverse(up.begin(), up.end());
  }
  const double chain_time =
      std::chrono::duration<double>(Clock::now() - chain_start).count();

  // 3. Compare with the chains of the breakpoint file (column indices). If
  // the f row carries -f, lower and upper chain are swapped; counted apart.
  HighsInt num_mismatch = 0;
  HighsInt num_swapped = 0;
  HighsInt num_chain_pts = 0;
  HighsInt num_file_pts = 0;
  for (HighsInt b = 0; b < num_block; b++) {
    const PWLBlock& block = lp.pwl_blocks_[b];
    std::vector<HighsInt> lo, up;
    for (HighsInt t : lower[b]) lo.push_back(cols[b][t]);
    for (HighsInt t : upper[b]) up.push_back(cols[b][t]);
    num_chain_pts += (HighsInt)(lo.size() + up.size());
    num_file_pts += (HighsInt)(block.extreme_indices_lower.size() +
                               block.extreme_indices_upper.size());
    const bool same = lo == block.extreme_indices_lower &&
                      up == block.extreme_indices_upper;
    const bool swapped = lo == block.extreme_indices_upper &&
                         up == block.extreme_indices_lower;
    if (!same && swapped) num_swapped++;
    if (!same && !swapped) num_mismatch++;
  }

  // 4. Use the computed chains: chain columns become extreme, all other
  // columns of the block removed; then the block descriptors are set from the
  // matrix (and recomputed after scaling in HEkk::initialiseForSolve).
  HighsInt num_bad = 0;
  if (use_chains) {
    for (HighsInt b = 0; b < num_block; b++) {
      PWLBlock& block = lp.pwl_blocks_[b];
      const std::vector<HighsInt>& col = cols[b];
      const HighsInt n = (HighsInt)col.size();
      if (n < 2) {
        num_bad++;
        continue;
      }
      std::vector<char> on_chain(n, 0);
      block.extreme_indices_lower.clear();
      block.extreme_indices_upper.clear();
      block.removed_indices.clear();
      for (HighsInt t : lower[b]) {
        block.extreme_indices_lower.push_back(col[t]);
        on_chain[t] = 1;
      }
      for (HighsInt t : upper[b]) {
        block.extreme_indices_upper.push_back(col[t]);
        on_chain[t] = 1;
      }
      for (HighsInt t = 0; t < n; t++) {
        if (on_chain[t]) {
          lp.col_block_type_[col[t]] = VariableType::cExtreme;
          lp.col_block_idx_[col[t]] = b;
        } else {
          block.removed_indices.push_back(col[t]);
          lp.col_block_type_[col[t]] = VariableType::cRemoved;
          lp.col_block_idx_[col[t]] = -2;
        }
      }
      block.set_r_val(lp.a_matrix_);
      block.set_inc(lp.a_matrix_);
      block.set_coef(lp.a_matrix_);
    }
  }

  // Own prefix "Block hull", so that no parser of "Breakpoint file read time"
  // picks it up. The solve scripts parse the first two lines, so keep
  // their format; "sort" is the ordering step 1.
  highsLogUser(options.log_options, HighsLogType::kInfo,
               "Block hull time: %.6f (sort %.6f, chains %.6f), blocks %d, "
               "breakpoints %d\n",
               order_time + chain_time, order_time, chain_time, (int)num_block,
               (int)num_bp);
  highsLogUser(options.log_options, HighsLogType::kInfo,
               "Block hull check: %d of %d blocks differ from the breakpoint "
               "file, chain points %d (file %d)\n",
               (int)num_mismatch, (int)num_block, (int)num_chain_pts,
               (int)num_file_pts);
  highsLogUser(options.log_options, HighsLogType::kInfo,
               "Block hull order: %d blocks with scattered columns, %d "
               "reversed, %d merged (at most %d runs), %d with equal x, %d "
               "swapped against the file; chains %s\n",
               (int)num_scattered, (int)num_reversed, (int)num_merged,
               (int)max_runs, (int)num_equal_x, (int)num_swapped,
               use_chains ? "computed" : "from file");
  if (num_bad) {
    highsLogUser(options.log_options, HighsLogType::kError,
                 "Block hull: %d blocks with fewer than two breakpoints\n",
                 (int)num_bad);
    return HighsStatus::kError;
  }
  return HighsStatus::kOk;
}

}
