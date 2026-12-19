use ssfp::{SSFP_METADATA, SSFP_MATRIX};
use ssfp::{SSFP_CTX_INIT, SSFP_CTX_MAT_MULT_UPDATE, SSFP_PUSH_OUTPUT, SSFP_CTX_SOLVE};

comptime global BATCH_SIZE: u32 = 32;
fn main(a: [[Field; 784]; BATCH_SIZE], b: [[Field; 64]; 784]) -> pub [[Field; 64]; BATCH_SIZE] {
    let res = comptime{
        SSFP_CTX_INIT();
        SSFP_CTX_MAT_MULT_UPDATE(2, 128, 4);

        let a_ssfp = SSFP_MATRIX::<BATCH_SIZE, 784>::init(1, SSFP_METADATA::unknown(), "a");
        let b_ssfp = SSFP_MATRIX::<784, 64>::init(1, SSFP_METADATA::unknown(), "b");
        SSFP_PUSH_OUTPUT(a_ssfp.mult_mat(b_ssfp));
        SSFP_CTX_SOLVE(false, false)
    };
    res
}
