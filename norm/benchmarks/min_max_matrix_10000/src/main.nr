use ssfp;
use ssfp::{SSFP_METADATA, SSFP};
use ssfp::SSFP_MATRIX;

global N: u32 = 10000;

fn main(data: [Field; N]) -> pub [Field; N] {
    min_max(data)
}

#[allow(dead_code)]
fn min_max(data: [Field; N]) -> [Field; N]{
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

        let d_md: SSFP_METADATA = SSFP_METADATA::unknown();
        let mat = SSFP_MATRIX::<1,N>::new_from_arr(1, d_md, "data");
        mat.check();

        let mat_min: SSFP = mat.min();
        let mat_max: SSFP = mat.max();
        let inv_denom: SSFP = (mat_max - mat_min).inv();

        let norm_mat = mat.add_val(-mat_min).mult_val(inv_denom);

        ssfp::SSFP_PUSH_OUTPUT(norm_mat.get_row(0));
        ssfp::SSFP_CTX_SOLVE(false, false)
    };
    res
}
