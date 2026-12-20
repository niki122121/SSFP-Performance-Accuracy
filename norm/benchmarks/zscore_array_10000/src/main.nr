use ssfp;
use ssfp::{SSFP_METADATA, SSFP};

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
        let mut d_arr: [SSFP; N] = [SSFP::default(); N];
        for i in 0..N{
            d_arr[i] = SSFP::init(1, d_md, f"data[{i}]");
            d_arr[i].check();
        }

        //reseting here is more optimal than adjusting all levels of d_arr when subtracting
        let avg: SSFP = (d_arr.reduce(|a,b| a + b) * invN).reset_full();
        let mut var: SSFP = SSFP::default();
        for i in 0..N{
            let dif_avg: SSFP = d_arr[i] - avg;
            var += (dif_avg * dif_avg);
        }
        var = (var * invN).sqrt();
        let inv_var: SSFP = var.inv();

        let mut norm_arr: [SSFP; N] = [SSFP::default(); N];
        for i in 0..N{
            norm_arr[i] = (d_arr[i] - avg) * inv_var;
        }
        ssfp::SSFP_PUSH_OUTPUTS(norm_arr);
        ssfp::SSFP_CTX_SOLVE(true, false)
    };
    res
}
