// TRICERATOPS: new file, not part of HiGHS 1.13.1
#include <vector>
#include <string>
#include "custom/CStatus.h"
#include "lp_data/HighsStatus.h"
#include "simplex/SimplexStruct.h"
#include "util/HVector.h"
#include "util/HighsSparseMatrix.h"



namespace Custom {

struct PWLBlock {
    std::vector<HighsInt> extreme_indices_lower;
    std::vector<HighsInt> extreme_indices_upper;
    std::vector<std::tuple<double, double>> inc_lower;
    std::vector<std::tuple<double, double>> inc_upper;
    
    HighsInt y_cache_lower = -1;
    HighsInt y_cache_upper = -1;

    std::vector<HighsInt> removed_indices;
    // All breakpoint (lambda) columns of the block as listed in the
    // breakpoint file, each once, in file order. Unless
    // breakpoint_hull_from_file is set, the chains above are computed from
    // these columns by computeBlockHulls at the start of the run clock.
    std::vector<HighsInt> bp_cols;
    std::vector<HighsInt> cons_indices;
    HighsInt sigma_index = -1;
    HighsInt tau_index = -1;
    BlockStatus status = BlockStatus::cError;
    HighsInt basis_index1 = -1;
    HighsInt basis_index2 = -1;
    HighsInt basis_index3 = -1;

    std::vector<double> y_block{0.0, 0.0, 0.0};
    std::vector<double> y_block_unit{0.0, 0.0, 0.0};
    std::vector<double> y_block_feas{0.0, 0.0, 0.0};
    
    double r_val = -1;

    // All lambda columns of the block (lower chain, interior of the upper
    // chain, removed columns) with their coefficients in the three block rows
    // cons_indices[0..2]; used for full evaluations of reduced costs and of
    // the pivotal row. Filled by set_coef.
    std::vector<HighsInt> all_cols;
    std::vector<double> coef_f;
    std::vector<double> coef_x;
    std::vector<double> coef_c;
    
    HighsStatus add_basis_index(HighsInt);
    HighsStatus remove_basis_index(HighsInt);
    HighsStatus clear_basis();
    double get_coef(const HighsSparseMatrix&, HighsInt, HighsInt);
    HighsStatus set_r_val(const HighsSparseMatrix&);
    HighsStatus set_inc(const HighsSparseMatrix&);
    HighsStatus set_coef(const HighsSparseMatrix&);
    void eval_work_dual(std::vector<double>&, const std::vector<int8_t>&) const;
    void eval_alpha_row(HVector&, const std::vector<int8_t>&) const;
    double get_work_dual_flo(const HighsInt, const HighsSparseMatrix&, const SimplexBasis&);
    double get_yta_flo(const HighsInt, const HighsSparseMatrix&);
    double get_alpha_row_flo(const HighsInt, const HighsSparseMatrix&);
    
    
};

}