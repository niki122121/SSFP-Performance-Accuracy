use ssfp;
use ssfp::{SSFP_METADATA, SSFP};
use ssfp::SSFP_MATRIX;

global N: u32 = 10000;

fn main(data: [Field; N]) -> pub [Field; N] {
    zscore(data)
}

#[allow(dead_code)]
fn zscore(data: [Field; N]) -> [Field; N]{
    let res = comptime{
        ssfp::SSFP_CTX_INIT();
        ssfp::SSFP_CTX_UPDATE(ssfp::SSFP_CTX_CONFIG{
            CTX_PRIORITY_MODE: 0,
            CTX_ZERO_AWARE_COMP: false,
            CTX_RESET_ROUND: false,
            CTX_INV_ROUND: false,
            CTX_INV_PRECISION_LVL: 2,
            CTX_LAZY_ZERO_ADJUST: false,
            CTX_LN_LAZY_BOUNDS: false,
        });

        let invN: SSFP = SSFP::new_from_int_const(1, N as Field).inv();

        let d_md: SSFP_METADATA = SSFP_METADATA::unknown();
        let mat = SSFP_MATRIX::<1, N>::new_from_arr(1, d_md, "data");
        mat.check();

        let avg: SSFP = mat.add_all() * invN;
        let avg_dif = mat.add_val(-avg);
        let avg_dif_sq = avg_dif.mult_elemwise(avg_dif);
        let var: SSFP = (avg_dif_sq.add_all() * invN).sqrt();
        let inv_var: SSFP = var.inv();

        let norm_mat = avg_dif.mult_val(inv_var);

        ssfp::SSFP_PUSH_OUTPUT(norm_mat.get_row(0));
        ssfp::SSFP_CTX_SOLVE(false, false)
    };
    res
}
