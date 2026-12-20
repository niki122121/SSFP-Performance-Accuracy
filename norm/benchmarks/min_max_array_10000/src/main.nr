use ssfp;
use ssfp::{SSFP_METADATA, SSFP};
use ssfp::Array_of_SSFP;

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
        let mut d_arr: [SSFP; N] = [SSFP::default(); N];
        for i in 0..N{
            d_arr[i] = SSFP::init(1, d_md, f"data[{i}]");
            d_arr[i].check();
        }
        let d_min: SSFP = d_arr.min();
        let d_max: SSFP = d_arr.max();
        let inv_denom: SSFP = (d_max - d_min).inv();

        let mut norm_arr: [SSFP; N] = [SSFP::default(); N];
        for i in 0..N{
            norm_arr[i] = (d_arr[i] - d_min) * inv_denom;
        }
        ssfp::SSFP_PUSH_OUTPUTS(norm_arr);
        ssfp::SSFP_CTX_SOLVE(true, false)
    };
    res
}
