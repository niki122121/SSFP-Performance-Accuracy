use ssfp;
use ssfp::{SSFP, SSFP_METADATA, SSFP_CTX_SOLVE};
use ssfp::ssfp_context::SSFP_CTX_CONFIG;

global N: u32 = 100;

fn main(data_1: [Field; N], data_2: [Field; N]) -> pub [bool; N] {
    let res = comptime {
        ssfp::SSFP_CTX_INIT_CUSTOM(32, 16, SSFP_CTX_CONFIG {
            CTX_PRIORITY_MODE: 0,
            CTX_ZERO_AWARE_COMP: false,
            CTX_RESET_ROUND: false,
            CTX_INV_ROUND: false,
            CTX_INV_PRECISION_LVL: 1,
            CTX_LAZY_ZERO_ADJUST: true,
            CTX_LN_LAZY_BOUNDS: true
        });

        let mut ssfp_1: [SSFP; N] = [SSFP::default(); N];
        let mut ssfp_2: [SSFP; N] = [SSFP::default(); N];

        for i in 0..N {
            ssfp_1[i] = SSFP::init(1, SSFP_METADATA::unknown(), f"data_1[{i}]");
            ssfp_2[i] = SSFP::init(1, SSFP_METADATA::unknown(), f"data_2[{i}]");
            ssfp_1[i].check();
            ssfp_2[i].check();
        }

        let first = ssfp_1[0].eq(ssfp_2[0]);
        let mut ssfp_res = [first; N];
        for i in 1..N {
            ssfp_res[i] = ssfp_1[i].eq(ssfp_2[i]);
        }

        ssfp::SSFP_PUSH_OUTPUTS(ssfp_res);
        SSFP_CTX_SOLVE(true, false)
    };
    res
}
