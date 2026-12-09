// TRICERATOPS: new file, not part of HiGHS 1.13.1
#include "custom/PWLStructure.h"
#include <cassert>
#include <algorithm>   

namespace Custom {
    HighsStatus PWLBlock::add_basis_index(HighsInt new_idx){
        assert(this->status != BlockStatus::cThreeBlock);
        if (this->basis_index1 == -1){
            assert(this->basis_index2 == -1 && this->basis_index3 == -1);
            this->basis_index1 = new_idx;
            this->status = BlockStatus::cOneBlock;
        } else if (this->basis_index2 == -1){
            assert(this->basis_index3 == -1);
            this->basis_index2 = new_idx;
            this->y_cache_lower = -1;
            this->y_cache_upper = -1;
            this->status = BlockStatus::cTwoBlock;
        } else if (this->basis_index3 == -1){
            this->basis_index3 = new_idx;
            this->status = BlockStatus::cThreeBlock;
        } else {
            this->status = BlockStatus::cError;
            return HighsStatus::kError;
        }
        return HighsStatus::kOk;
    }

    HighsStatus PWLBlock::remove_basis_index(HighsInt out_idx){
        if (basis_index1 == out_idx) {
            this->basis_index1 = this->basis_index2;
            this->basis_index2 = this->basis_index3;
            this->basis_index3 = -1;
        } else if (basis_index2 == out_idx) {
            this->basis_index2 = this->basis_index3;
            this->basis_index3 = -1;
        } else if (this->basis_index3 == out_idx) {
            this->basis_index3 = -1;
        } else {
            this->status = BlockStatus::cError;
            assert(false);
            return HighsStatus::kError;
        }

        if (this->basis_index1 == -1) {
            assert(this->basis_index2 == -1);
            assert(this->basis_index3 == -1);
            this->status = BlockStatus::cError;
            assert(false);
            return HighsStatus::kError;
        } else if (this->basis_index2 == -1) {
            assert(this->basis_index3 == -1);
            this->status = BlockStatus::cOneBlock;
        } else if (basis_index3 == -1) {
            this->y_cache_lower = -1;
            this->y_cache_upper = -1;
            this->status = BlockStatus::cTwoBlock;
        } else {
            this->status = BlockStatus::cThreeBlock;
        }

        return HighsStatus::kOk;
    }

    
    HighsStatus PWLBlock::clear_basis(){
        this->status = BlockStatus::cInitialized;
        this->basis_index1 = -1;
        this->basis_index2 = -1;
        this->basis_index3 = -1;
        return HighsStatus::kOk;
    }

    double PWLBlock::get_coef(const HighsSparseMatrix& a_matrix, HighsInt col, HighsInt row) {
        for (HighsInt iEl = a_matrix.start_[col]; iEl < a_matrix.start_[col+1]; iEl++){
            if (a_matrix.index_[iEl] == row) return a_matrix.value_[iEl];
        }
        return 0.0;
    }

    HighsStatus PWLBlock::set_r_val(const HighsSparseMatrix& a_matrix){
        // Recomputed after scaling (HEkk::initialiseForSolve)
        this->r_val = -1;
        for(HighsInt use_col : this->extreme_indices_lower){
            double value1 = 0.0;
            for (HighsInt cnt = 0; cnt < 3; cnt++){
                double tmp = get_coef(a_matrix, use_col, cons_indices[cnt]);
                value1 += tmp * tmp;
            }
            if(value1 > this->r_val) this->r_val = value1;
        }
        for(HighsInt use_col : this->extreme_indices_upper){
            double value1 = 0.0;
            for (HighsInt cnt = 0; cnt < 3; cnt++){
                double tmp = get_coef(a_matrix, use_col, cons_indices[cnt]);
                value1 += tmp * tmp;
            }
            if(value1 > this->r_val) this->r_val = value1;
        }
        return HighsStatus::kOk;
    }
    
    HighsStatus PWLBlock::set_inc(const HighsSparseMatrix& a_matrix){
        // Recomputed after scaling (HEkk::initialiseForSolve)
        this->inc_lower.clear();
        this->inc_upper.clear();
        for(size_t i = 0; i < this->extreme_indices_lower.size() - 1; i++){
            HighsInt ex_idx_0 = this->extreme_indices_lower[i];
            HighsInt ex_idx_1 = this->extreme_indices_lower[i+1];
            double val_0 = get_coef(a_matrix, ex_idx_1, cons_indices[0]) - get_coef(a_matrix, ex_idx_0, cons_indices[0]);
            double val_1 = get_coef(a_matrix, ex_idx_1, cons_indices[1]) - get_coef(a_matrix, ex_idx_0, cons_indices[1]);
            assert (val_1 > 0);
            this->inc_lower.emplace_back(val_0, val_1);
        }
        for(size_t i = 0; i < this->extreme_indices_upper.size() - 1; i++){
            HighsInt ex_idx_0 = this->extreme_indices_upper[i];
            HighsInt ex_idx_1 = this->extreme_indices_upper[i+1];
            double val_0 = get_coef(a_matrix, ex_idx_1, cons_indices[0]) - get_coef(a_matrix, ex_idx_0, cons_indices[0]);
            double val_1 = get_coef(a_matrix, ex_idx_1, cons_indices[1]) - get_coef(a_matrix, ex_idx_0, cons_indices[1]);
            assert (val_1 > 0);
            this->inc_upper.emplace_back(val_0, val_1);
        }
        return HighsStatus::kOk;
    }


    HighsStatus PWLBlock::set_coef(const HighsSparseMatrix& a_matrix){
        all_cols.clear();
        coef_f.clear();
        coef_x.clear();
        coef_c.clear();
        auto add = [&](HighsInt iCol){
            all_cols.push_back(iCol);
            coef_f.push_back(get_coef(a_matrix, iCol, cons_indices[0]));
            coef_x.push_back(get_coef(a_matrix, iCol, cons_indices[1]));
            coef_c.push_back(get_coef(a_matrix, iCol, cons_indices[2]));
        };
        for (HighsInt iCol : extreme_indices_lower) add(iCol);
        for (size_t t = 1; t + 1 < extreme_indices_upper.size(); t++) add(extreme_indices_upper[t]);
        for (HighsInt iCol : removed_indices) add(iCol);
        return HighsStatus::kOk;
    }

    // Reduced costs of all lambda columns: y^T a_j over the three block rows,
    // as in get_yta_flo, and 0 for basic columns. Basic status is taken from
    // nonbasic_flag, since basis_index* are not maintained by the dual simplex.
    void PWLBlock::eval_work_dual(std::vector<double>& work_dual,
                                  const std::vector<int8_t>& nonbasic_flag) const {
        const double yf = y_block[0], yx = y_block[1], yc = y_block[2];
        const HighsInt n = (HighsInt) all_cols.size();
        for (HighsInt t = 0; t < n; t++) {
            const HighsInt iCol = all_cols[t];
            work_dual[iCol] = nonbasic_flag[iCol]
                ? yf * coef_f[t] + yx * coef_x[t] + yc * coef_c[t] : 0.0;
        }
    }

    // Pivotal-row entries of all nonbasic lambda columns, as in get_alpha_row_flo.
    void PWLBlock::eval_alpha_row(HVector& row_ap,
                                  const std::vector<int8_t>& nonbasic_flag) const {
        const double uf = y_block_unit[0], ux = y_block_unit[1], uc = y_block_unit[2];
        const HighsInt n = (HighsInt) all_cols.size();
        for (HighsInt t = 0; t < n; t++) {
            const HighsInt iCol = all_cols[t];
            if (!nonbasic_flag[iCol]) continue;
            const double alpha = uf * coef_f[t] + ux * coef_x[t] + uc * coef_c[t];
            if (fabs(alpha) < kHighsTiny) continue;
            row_ap.array[iCol] = alpha;
            row_ap.index[row_ap.count++] = iCol;
        }
    }

    double PWLBlock::get_work_dual_flo(const HighsInt idx, const HighsSparseMatrix& a_matrix, const SimplexBasis& basis) {
        if (basis.nonbasicFlag_[idx] == false) {
            return 0.0;
        }
        else {
            return get_yta_flo(idx, a_matrix);
        }
    }

    double PWLBlock::get_yta_flo(const HighsInt idx, const HighsSparseMatrix& a_matrix) {
        double value = 0.0;
        for (HighsInt iEl = a_matrix.start_[idx]; iEl < a_matrix.start_[idx+1]; iEl++){
            HighsInt ln_idx = a_matrix.index_[iEl];
            HighsInt y_idx = 0;
            for (HighsInt cnt = 0; cnt < 3; cnt++) {
                if (this->cons_indices[cnt] == ln_idx) {
                    y_idx = cnt;
                    break;
                }
            }
            value += y_block[y_idx] * a_matrix.value_[iEl];
        }
        return value;
    }

    double PWLBlock::get_alpha_row_flo(const HighsInt idx, const HighsSparseMatrix& a_matrix) {
        double value = 0.0;
        for (HighsInt iEl = a_matrix.start_[idx]; iEl < a_matrix.start_[idx+1]; iEl++){
            HighsInt ln_idx = a_matrix.index_[iEl];
            HighsInt y_idx = 0;
            for (HighsInt cnt = 0; cnt < 3; cnt++) {
                if (this->cons_indices[cnt] == ln_idx) {
                    y_idx = cnt;
                    break;
                }
            }
            value += y_block_unit[y_idx] * a_matrix.value_[iEl];
        }
        return value;
    }
}