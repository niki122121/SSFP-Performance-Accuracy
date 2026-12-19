use ssfp::{SSFP, SSFP_METADATA, SSFP_MATRIX};
use ssfp::{lvl_bits};
use ssfp::{SSFP_CTX_INIT_CUSTOM, SSFP_CTX_CONFIG, SSFP_CTX_SOLVE, SSFP_PUSH_OUTPUT, SSFP_CTX_MAT_MULT_UPDATE};
use ssfp::ssfp_context;
use std::{static_assert};

// bit settings
comptime global MAT_TRAIN_WB: u32 = 32;
comptime global MAT_TRAIN_DB: u32 = 16;
comptime global W1_PACK_WHOLE_BITS: u32 = 17; //agressive packing of W1 (this might cause error due to overflow)


// basic fcnn params
comptime global BATCH_SIZE: u32 = 4;    // use 64 for train_ssfp_fcnn.py
comptime global INPUT_SIZE: u32 = 784;
comptime global HIDDEN_SIZE_1: u32 = 64;
comptime global HIDDEN_SIZE_2: u32 = 32;
comptime global OUTPUT_SIZE: u32 = 10;
comptime global OUTPUT_SIZE_BITS: u32 = 4;
comptime global DZ1_BITS: u128 = 15;
comptime global MAX_TRAINING_BATCHES: u32 = 1024;

global OUTPUT_SIZE_RT: u32 = comptime{OUTPUT_SIZE};
global OUTPUT_SIZE_BITS_RT: u32 = comptime{OUTPUT_SIZE_BITS};
global BATCH_SIZE_RT: u32 = comptime{BATCH_SIZE};

comptime mut global INV_256: SSFP = SSFP::default();
comptime mut global LEARNING_RATE: SSFP = SSFP::default();
comptime mut global BATCH_SIZE_INV: SSFP = SSFP::default();

comptime global SSFP_MD_DEFAULT: SSFP_METADATA = SSFP_METADATA::default();
comptime global SSFP_MD_NEG: SSFP_METADATA = SSFP_METADATA{sgnKnown: true, sgnPos: false};
comptime global SSFP_MD_UNKNOWN: SSFP_METADATA = SSFP_METADATA{sgnKnown: false, sgnPos: true};

//mod tests;
// ----------------------------------------------------------------------------------

comptime fn relu<let M: u32, let N: u32>(mat_ssfp: SSFP_MATRIX<M,N>) -> SSFP_MATRIX<M,N>{
    if mat_ssfp.md.sgnKnown{
        if mat_ssfp.md.sgnPos{
            mat_ssfp
        }else{
            SSFP_MATRIX::default_custom(0, 0)
        }
    }else{
        let (mat, BITS): (CtString, u32) = (mat_ssfp.mat, lvl_bits(mat_ssfp.lvl));
        let res_ij: CtString = f"ssfp::relu_sgnU::<{BITS}>({mat}[i][j])";
        SSFP_MATRIX::new_from_double_loop(mat_ssfp.lvl, SSFP_MD_DEFAULT, res_ij)
    }
}
comptime fn relu_der<let M: u32, let N: u32>(mat_ssfp: SSFP_MATRIX<M,N>) -> SSFP_MATRIX<M,N>{
    if mat_ssfp.md.sgnKnown{
        if mat_ssfp.md.sgnPos{
            SSFP_MATRIX::default_custom(1, 0)
        }else{
            SSFP_MATRIX::default_custom(0, 0)
        }
    }else{
        let (mat, BITS): (CtString, u32) = (mat_ssfp.mat, lvl_bits(mat_ssfp.lvl));
        let res_ij: CtString = f"ssfp::relu_der_sgnU::<{BITS}>({mat}[i][j])";
        SSFP_MATRIX::new_from_double_loop(0, SSFP_MD_DEFAULT, res_ij)
    }
}

#[allow(dead_code)]
fn sub_max_by_rows<let BITS: u32>
(logits: [[Field; OUTPUT_SIZE_RT]; BATCH_SIZE_RT]) -> [[Field; OUTPUT_SIZE_RT]; BATCH_SIZE_RT]
{
    let mut logits_adj: [[Field; OUTPUT_SIZE_RT]; BATCH_SIZE_RT] = [[0; OUTPUT_SIZE_RT]; BATCH_SIZE_RT];
    for i in 0..BATCH_SIZE_RT{
        let v_arr: [Field; OUTPUT_SIZE_RT] = logits[i];
        let maxVal: Field = ssfp::ssfp_internal::max_unchecked(v_arr);
        for j in 0..OUTPUT_SIZE_RT{
            (maxVal - v_arr[j]).assert_max_bit_size::<BITS + 1>();
            logits_adj[i][j] = logits[i][j] - maxVal;
        }
    }
    logits_adj
}
comptime fn softmax(logits: SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>) -> SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>{
    let (l_mat, BITS): (CtString, u32) = (logits.mat, lvl_bits(logits.lvl));
    let logits_adj_op: CtString = f"sub_max_by_rows::<{BITS}>({l_mat})";
    let logits_adj = SSFP_MATRIX::<BATCH_SIZE, OUTPUT_SIZE>::new(logits.lvl, SSFP_MD_NEG, logits_adj_op);
    let exponentials = logits_adj.exp();
    let exp_sum = exponentials.add_cols();
    let exp_sum_inv = exp_sum.inv();

    let (exp_mat, exp_sum_inv_mat): (CtString, CtString) = (exponentials.mat, exp_sum_inv.mat);
    let res_ij: CtString = f"{exp_mat}[i][j] * {exp_sum_inv_mat}[i][0]"; // compute probabilities
    SSFP_MATRIX::new_from_double_loop(exponentials.lvl + exp_sum_inv.lvl, SSFP_MD_DEFAULT, res_ij)
}


#[allow(dead_code)]
fn select_correct_probs_rt(
    probabilites: [[Field; OUTPUT_SIZE_RT]; BATCH_SIZE_RT], labels_adj: [[Field; OUTPUT_SIZE_RT]; BATCH_SIZE_RT]
) -> [Field; BATCH_SIZE_RT]{
    let mut correct_probs: [Field; BATCH_SIZE_RT] = [0; BATCH_SIZE_RT];
    for i in 0..BATCH_SIZE_RT{
        for j in 0..OUTPUT_SIZE_RT{
            correct_probs[i] = correct_probs[i] + probabilites[i][j] * labels_adj[i][j];
        }
    }
    correct_probs
}
comptime fn cross_entropy_loss(
    probabilites: SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>, labels_adj: SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>
) -> SSFP{
    let probabilites_mat: CtString = probabilites.mat;
    let labels_adj_mat: CtString = labels_adj.mat;
    let correct_probs_res: CtString = f"select_correct_probs_rt({probabilites_mat},{labels_adj_mat})";
    let correct_probs_var: CtString = ssfp_context::append_ctx_Var(f"[Field; {BATCH_SIZE}]", correct_probs_res);
    let correct_probs = SSFP_MATRIX::<1, BATCH_SIZE>::new_from_arr(probabilites.lvl, probabilites.md, correct_probs_var);

    let loss: SSFP = -(correct_probs.ln().add_cols().get_val(0,0) * BATCH_SIZE_INV);
    loss
}


comptime fn forward(
    x: SSFP_MATRIX<BATCH_SIZE, INPUT_SIZE>,
    W1: SSFP_MATRIX<INPUT_SIZE, HIDDEN_SIZE_1>,
    W2: SSFP_MATRIX<HIDDEN_SIZE_1, HIDDEN_SIZE_2>,
    W3: SSFP_MATRIX<HIDDEN_SIZE_2, OUTPUT_SIZE>,
    b1: SSFP_MATRIX<1, HIDDEN_SIZE_1>,
    b2: SSFP_MATRIX<1, HIDDEN_SIZE_2>,
    b3: SSFP_MATRIX<1, OUTPUT_SIZE>
) -> (
    SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>,
    SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_1>,
    SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_1>,
    SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_2>,
    SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_2>
){
    let z1 = x.mult_mat(W1).add_broadcasted(b1);
    let a1 = relu(z1);

    let z2 = a1.mult_mat(W2).add_broadcasted(b2);
    let a2 = relu(z2);

    let z3 = a2.mult_mat(W3).add_broadcasted(b3);
    let probabilites = softmax(z3);

    (probabilites, z1, a1, z2, a2)
}


comptime fn backward(
    x: SSFP_MATRIX<BATCH_SIZE, INPUT_SIZE>,
    labels_adj: SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>,
    probabilites: SSFP_MATRIX<BATCH_SIZE, OUTPUT_SIZE>,
    z1: SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_1>,
    a1: SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_1>,
    z2: SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_2>,
    a2: SSFP_MATRIX<BATCH_SIZE, HIDDEN_SIZE_2>,
    W2: SSFP_MATRIX<HIDDEN_SIZE_1, HIDDEN_SIZE_2>,
    W3: SSFP_MATRIX<HIDDEN_SIZE_2, OUTPUT_SIZE>
) -> (
    SSFP_MATRIX<INPUT_SIZE, HIDDEN_SIZE_1>,
    SSFP_MATRIX<1, HIDDEN_SIZE_1>,
    SSFP_MATRIX<HIDDEN_SIZE_1, HIDDEN_SIZE_2>,
    SSFP_MATRIX<1, HIDDEN_SIZE_2>,
    SSFP_MATRIX<HIDDEN_SIZE_2, OUTPUT_SIZE>,
    SSFP_MATRIX<1, OUTPUT_SIZE>
){
    // Note the multiplication by Learning Rate here. It propagates downwards to all our matrices and we avoid
    // having to do it at the end (tipically W -= dW * LR, but here it is already backed in).
    // Also, we do a manual reset of dz3 (by testing it gave us slightly less acir opcodes)
    let dz3 = (probabilites - labels_adj).mult_val(BATCH_SIZE_INV).mult_val(LEARNING_RATE).reset_full();
    let dW3 = a2.transpose().mult_mat(dz3);
    let db3 = dz3.add_rows();
    let da2 = dz3.mult_mat(W3.transpose());

    let dz2 = da2.mult_elemwise(relu_der(z2));
    let dW2 = a1.transpose().mult_mat(dz2);
    let db2 = dz2.add_rows();
    let da1 = dz2.mult_mat(W2.transpose());

    // manual reset of dz1 is purely for convinience as it makes level dW1 = 2
    // This coincides with the starting level of W1 and allows us to avoid an expensive reset of all it's elements
    let dz1 = da1.mult_elemwise(relu_der(z1)).reset_full();

    // This check is key as it constarins the updated weights_1 without explicitly calling .check() on the entire weight matrix
    // the chosen DZ1_BITS combined with the known ranges of x and the known number of batches to be performed when training
    // allows us to establish this limit.
    dz1.check_raw_bit_size(DZ1_BITS as u32);
    let dW1 = x.transpose().mult_mat(dz1);
    let db1 = dz1.add_rows();

    (dW1, db1, dW2, db2, dW3, db3)
}




unconstrained fn arr_colwise_max_rt<let N_SAMPLES: u32>(mat: [[Field; OUTPUT_SIZE_RT]; N_SAMPLES]) -> [Field; N_SAMPLES]{
    let mut indxs: [Field; N_SAMPLES] = [0; N_SAMPLES];
    for i in 0..N_SAMPLES{
        let mut val: Field = mat[i][0];
        for j in 0..OUTPUT_SIZE_RT{
            if ssfp::lt_custom_all_unc(val, mat[i][j]){
                val = mat[i][j];
                indxs[i] = j as Field;
            }
        }
    }
    indxs
}
#[allow(dead_code)]
fn accuracy_count_rt<let N_SAMPLES: u32, let BITS: u32>(probabilites: [[Field; OUTPUT_SIZE_RT]; N_SAMPLES], labels: [Field; N_SAMPLES]) -> Field{
    let mut correct_count: Field = 0;
    // Safety: max val indices are properly checked and constrained
    let indxs: [Field; N_SAMPLES] = unsafe{arr_colwise_max_rt::<N_SAMPLES>(probabilites)};
    for i in 0..N_SAMPLES{
        let maxVal_i: Field = probabilites[i][indxs[i] as u32];
        for j in 0..OUTPUT_SIZE_RT {
            assert(ssfp::sign_abs::<BITS,0,1>(maxVal_i - probabilites[i][j]).0 == 1);
        }
        correct_count = correct_count + ((indxs[i] == labels[i]) as Field);
    }
    correct_count
}
#[allow(dead_code)]
comptime fn accuracy_count<let N_SAMPLES: u32>(probabilites: SSFP_MATRIX<N_SAMPLES, OUTPUT_SIZE>, labels: CtString) -> CtString{
    let probabilites_mat: CtString = probabilites.mat;
    let probabilites_BITS: u32 = lvl_bits(probabilites.lvl);
    ssfp_context::append_ctx_var_Field(f"accuracy_count_rt::<{N_SAMPLES},{probabilites_BITS}>({probabilites_mat},{labels})")
}




//-----------------------------------------------------------------------------------------------------------------------------------------------
//-----------------------------------------------------------------------------------------------------------------------------------------------


unconstrained fn adjust_labels_unc<let N_SAMPLES: u32>(labels: [Field; N_SAMPLES]) -> [[Field; OUTPUT_SIZE_RT]; N_SAMPLES]{
    let mut res: [[Field; OUTPUT_SIZE_RT]; N_SAMPLES] = [[0; OUTPUT_SIZE_RT]; N_SAMPLES];
    for i in 0..N_SAMPLES{
        res[i][labels[i] as u32] = 1;
    }
    res
}
#[allow(dead_code)]
fn validate_and_adjust_labels_rt<let N_SAMPLES: u32>(labels: [Field; N_SAMPLES]) -> [[Field; OUTPUT_SIZE_RT]; N_SAMPLES]{
    let MAX_LABEL: Field = (OUTPUT_SIZE_RT as Field) - 1Field;
    // Safety: res is properly checked and contrained later when invoked
    let labels_adj: [[Field; OUTPUT_SIZE_RT]; N_SAMPLES] = unsafe{adjust_labels_unc::<N_SAMPLES>(labels)};

    for i in 0..N_SAMPLES{
        // make sure label values are in range [0, MAX_LABEL];
        labels[i].assert_max_bit_size::<OUTPUT_SIZE_BITS_RT>();
        (MAX_LABEL - labels[i]).assert_max_bit_size::<OUTPUT_SIZE_BITS_RT>();

        // constrain bits from unsafe function and check that they are all zeroes except one (which is equal to 1)
        for j in 0..OUTPUT_SIZE_RT{
            labels_adj[i][j].assert_max_bit_size::<1>();
        }
        assert_eq(labels_adj[i].reduce(|a, b| a + b), 1);

        // make sure that the position of the 1 matches the correct label value
        for j in 0..OUTPUT_SIZE_RT{
            assert_eq(labels[i] * labels_adj[i][j], (j as Field) * labels_adj[i][j]);
        }
    }
    labels_adj
}
comptime fn validate_and_adjust_labels<let N_SAMPLES: u32>(labels_train_ctstr: CtString) -> SSFP_MATRIX<N_SAMPLES, OUTPUT_SIZE>{
    let l_adj_ctstr: CtString = f"validate_and_adjust_labels_rt::<{N_SAMPLES}>({labels_train_ctstr})";
    let l_adj_ctstr_var: CtString = ssfp_context::append_ctx_Var(f"[[Field; {OUTPUT_SIZE}]; {N_SAMPLES}]", l_adj_ctstr);
    SSFP_MATRIX::new(0, SSFP_MD_DEFAULT, l_adj_ctstr_var)
}

// input data, labels, weights and biases. Outputs loss, updated weights and updated biases
pub fn train_batch(
    learning_rate: Field,
    data_train: [[Field; INPUT_SIZE]; BATCH_SIZE],
    labels_train: [Field; BATCH_SIZE],
    W1_raw: [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    W2_raw: [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    W3_raw: [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    b1_raw: [[Field; HIDDEN_SIZE_1]; 1],
    b2_raw: [[Field; HIDDEN_SIZE_2]; 1],
    b3_raw: [[Field; OUTPUT_SIZE]; 1]
) -> (
    Field, 
    [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    [[Field; HIDDEN_SIZE_1]; 1],
    [[Field; HIDDEN_SIZE_2]; 1],
    [[Field; OUTPUT_SIZE]; 1]
){
    let res = comptime{
        static_assert(
            ((BATCH_SIZE as u128) * (MAX_TRAINING_BATCHES as u128)* (1u128 << DZ1_BITS))
            <= (1u128 << ((W1_PACK_WHOLE_BITS + 2 * MAT_TRAIN_DB - 2) as u128)),
            "DZ1_BITS is too large to guarantee W1 remains in range"
        );

        SSFP_CTX_INIT_CUSTOM(MAT_TRAIN_WB, MAT_TRAIN_DB, SSFP_CTX_CONFIG{
            CTX_PRIORITY_MODE: 0,
            CTX_ZERO_AWARE_COMP: false, 
            CTX_RESET_ROUND: false,
            CTX_INV_ROUND: false, 
            CTX_INV_PRECISION_LVL: 1,
            CTX_LAZY_ZERO_ADJUST: true,
            CTX_LN_LAZY_BOUNDS: false
        });

        SSFP_CTX_MAT_MULT_UPDATE(2, 64, 8);

        INV_256 = SSFP::new_from_const(1, ((1u128 << (MAT_TRAIN_DB as u128)) / 256u128) as Field);
        LEARNING_RATE = SSFP::init(1, SSFP_METADATA::default(), "learning_rate");
        BATCH_SIZE_INV = SSFP::new_from_const(1, ((1u128 << (MAT_TRAIN_DB as u128)) / (BATCH_SIZE as u128)) as Field);

        // W1 is level 2 so we avoid an expensive reset at the en of the batch when updating and hashing weights
        // Note we do NOT check the weight and bias matrices as the check is essentially done by the hash.
        // Otherwise we would need to invoke .check()
        let W1 = SSFP_MATRIX::<INPUT_SIZE, HIDDEN_SIZE_1>::init(2, SSFP_MD_DEFAULT, "W1_raw");
        let W2 = SSFP_MATRIX::<HIDDEN_SIZE_1, HIDDEN_SIZE_2>::init(1, SSFP_MD_DEFAULT, "W2_raw");
        let W3 = SSFP_MATRIX::<HIDDEN_SIZE_2, OUTPUT_SIZE>::init(1, SSFP_MD_DEFAULT, "W3_raw");
        let b1 = SSFP_MATRIX::<1, HIDDEN_SIZE_1>::init(1, SSFP_MD_UNKNOWN, "b1_raw");
        let b2 = SSFP_MATRIX::<1, HIDDEN_SIZE_2>::init(1, SSFP_MD_UNKNOWN, "b2_raw");
        let b3 = SSFP_MATRIX::<1, OUTPUT_SIZE>::init(1, SSFP_MD_UNKNOWN, "b3_raw");

        
        let x_train_raw = SSFP_MATRIX::<BATCH_SIZE, INPUT_SIZE>::init_from_ints(SSFP_MD_DEFAULT, "data_train");
        x_train_raw.check_raw_bit_size(8);
        let x_train = x_train_raw.mult_val(INV_256);

        let labels_adj_train = validate_and_adjust_labels::<BATCH_SIZE>("labels_train");

        // BATCH TRAIN ---------------------------------------------------------------------------------------------------------------------------
        let (probabilities, z1, a1, z2, a2) = forward(x_train, W1, W2, W3, b1, b2, b3);

        let loss: SSFP = cross_entropy_loss(probabilities, labels_adj_train);

        let (dW1, db1, dW2, db2, dW3, db3) = 
        backward(x_train, labels_adj_train, probabilities, z1, a1, z2, a2, W2, W3);

        // Update 
        // Note we dont adjust by Learning Rate as this is done in backpropagation automatically
        // Also note that W1 is not reset. We try to avoid reseting this larger matrix and decide to set W1 as well as dW1 to lvl 2
        // Also reset constrains its input, so the rest of parameters are constrained to their bid width.
        let W1_updated = W1 - dW1;
        let b1_updated = (b1 - db1).reset_full();
        let W2_updated = (W2 - dW2).reset_full();
        let b2_updated = (b2 - db2).reset_full();
        let W3_updated = (W3 - dW3).reset_full();
        let b3_updated = (b3 - db3).reset_full();

        let lvl_err_msg: CtString = "Levels must match so compiled code can be reused for more batches and epochs";
        static_assert(W1.lvl == W1_updated.lvl, lvl_err_msg);
        static_assert(b1.lvl == b1_updated.lvl, lvl_err_msg);
        static_assert(W2.lvl == W2_updated.lvl, lvl_err_msg);
        static_assert(b2.lvl == b2_updated.lvl, lvl_err_msg);
        static_assert(W3.lvl == W3_updated.lvl, lvl_err_msg);
        static_assert(b3.lvl == b3_updated.lvl, lvl_err_msg);

        SSFP_PUSH_OUTPUT(loss);
        SSFP_PUSH_OUTPUT(W1_updated);
        SSFP_PUSH_OUTPUT(W2_updated);
        SSFP_PUSH_OUTPUT(W3_updated);
        SSFP_PUSH_OUTPUT(b1_updated);
        SSFP_PUSH_OUTPUT(b2_updated);
        SSFP_PUSH_OUTPUT(b3_updated);

        SSFP_CTX_SOLVE(false, false)
    };
    println(res.0);
    res
}



global TOTAL_LENG: u32 = INPUT_SIZE * HIDDEN_SIZE_1 + 
HIDDEN_SIZE_1 * HIDDEN_SIZE_2 + HIDDEN_SIZE_2 * OUTPUT_SIZE + 
HIDDEN_SIZE_1 + HIDDEN_SIZE_2 + OUTPUT_SIZE;

global LVL_1_BITS_G: u32 = MAT_TRAIN_WB + MAT_TRAIN_DB;
global W1_BITS_G: u32 = W1_PACK_WHOLE_BITS + 2 * MAT_TRAIN_DB;

global FIELD_BITS: u32 = (std::field::modulus_num_bits() as u32) - 1;
global K_W1: u32 = FIELD_BITS / (W1_BITS_G + 1);
global K_OTHERS: u32 = FIELD_BITS / (LVL_1_BITS_G + 1);

global W1_START: u32 = 0;
global W2_START: u32 = W1_START + (INPUT_SIZE * HIDDEN_SIZE_1 + K_W1 - 1) / K_W1;
global W3_START: u32 = W2_START + (HIDDEN_SIZE_1 * HIDDEN_SIZE_2 + K_OTHERS - 1) / K_OTHERS;
global b1_START: u32 = W3_START + (HIDDEN_SIZE_2 * OUTPUT_SIZE + K_OTHERS - 1) / K_OTHERS;
global b2_START: u32 = b1_START + (HIDDEN_SIZE_1 + K_OTHERS - 1) / K_OTHERS;
global b3_START: u32 = b2_START + (HIDDEN_SIZE_2 + K_OTHERS - 1) / K_OTHERS;
global PACKED_TOTAL: u32 = b3_START + (OUTPUT_SIZE + K_OTHERS - 1) / K_OTHERS;

// Hashing code -----------------------------------------------------
#[allow(dead_code)]
fn flatten_raw<let M: u32, let N: u32, let IDX: u32>(flat_arr: &mut [Field; TOTAL_LENG], mat: [[Field; N]; M]){
    for i in 0..M{
        for j in 0..N{
            flat_arr[i + M*j + IDX] = mat[i][j];
        }
    }
}

#[allow(dead_code)]
fn pack<let M: u32, let N: u32, let START: u32, let BITS: u32>(packed_arr: &mut [Field; PACKED_TOTAL], mat: [[Field; N]; M]) {
    let K: u32 = 253 / (BITS + 1);
    let full_groups: u32 = M * N / K;
    let rem: u32 = M * N % K;
    let offset: Field = 2.pow_32(BITS as Field);
    let base: Field = offset * 2;
    for g in 0..full_groups {
        let mut acc: Field = 0;
        for s in 0..K {
            let linear: u32 = g * K + K - 1 - s;
            let i: u32 = linear % M;
            let j: u32 = linear / M;
            acc = acc * base + mat[i][j] + offset;
        }
        packed_arr[START + g] = acc;
    }
    if rem != 0 {
        let mut acc: Field = 0;
        for s in 0..rem {
            let linear: u32 = full_groups * K + rem - 1 - s;
            let i: u32 = linear % M;
            let j: u32 = linear / M;
            acc = acc * base + mat[i][j] + offset;
        }
        packed_arr[START + full_groups] = acc;
    }
}

#[allow(dead_code)]
fn hash_all(
    W1: [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    W2: [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    W3: [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    b1: [[Field; HIDDEN_SIZE_1]; 1],
    b2: [[Field; HIDDEN_SIZE_2]; 1],
    b3: [[Field; OUTPUT_SIZE]; 1]) -> Field
{
    let mut packed_arr: [Field; PACKED_TOTAL] = [0; PACKED_TOTAL];
    pack::<INPUT_SIZE, HIDDEN_SIZE_1, W1_START, W1_BITS_G>(&mut packed_arr, W1);
    pack::<HIDDEN_SIZE_1, HIDDEN_SIZE_2, W2_START, LVL_1_BITS_G>(&mut packed_arr, W2);
    pack::<HIDDEN_SIZE_2, OUTPUT_SIZE, W3_START, LVL_1_BITS_G>(&mut packed_arr, W3);
    pack::<1, HIDDEN_SIZE_1, b1_START, LVL_1_BITS_G>(&mut packed_arr, b1);
    pack::<1, HIDDEN_SIZE_2, b2_START, LVL_1_BITS_G>(&mut packed_arr, b2);
    pack::<1, OUTPUT_SIZE, b3_START, LVL_1_BITS_G>(&mut packed_arr, b3);

    let h: Field = poseidon::poseidon2::Poseidon2::hash(packed_arr, PACKED_TOTAL);
    h
}


// Default main, computes hashes and only outputs 4 results
fn main(
    learning_rate: pub Field,
    data_train: [[Field; INPUT_SIZE]; BATCH_SIZE],
    labels_train: [Field; BATCH_SIZE],
    W1_raw: [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    W2_raw: [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    W3_raw: [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    b1_raw_arr: [Field; HIDDEN_SIZE_1],
    b2_raw_arr: [Field; HIDDEN_SIZE_2],
    b3_raw_arr: [Field; OUTPUT_SIZE]
) -> pub (Field, Field, Field, Field) {
    let b1_raw: [[Field; HIDDEN_SIZE_1]; 1] = [b1_raw_arr; 1];
    let b2_raw: [[Field; HIDDEN_SIZE_2]; 1] = [b2_raw_arr; 1];
    let b3_raw: [[Field; OUTPUT_SIZE]; 1] = [b3_raw_arr; 1];

    #[allow(unused_variables)]
    let (loss, W1_updated, W2_updated, W3_updated, b1_updated, b2_updated, b3_updated)
    = train_batch(learning_rate, data_train, labels_train, W1_raw, W2_raw, W3_raw, b1_raw, b2_raw, b3_raw);

    let h_og: Field = hash_all(W1_raw, W2_raw, W3_raw, b1_raw, b2_raw, b3_raw);
    let h_new: Field = hash_all(W1_updated, W2_updated, W3_updated, b1_updated, b2_updated, b3_updated);
    // let h_og: Field = 0;    
    // let h_new: Field = 0;

    (learning_rate, loss, h_og, h_new)
}




/*
// Printing main, use this one for training with train_ssfp_fcnn.py
fn main(
    learning_rate: pub Field,
    data_train: [[Field; INPUT_SIZE]; BATCH_SIZE],
    labels_train: [Field; BATCH_SIZE],
    W1_raw: [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    W2_raw: [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    W3_raw: [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    b1_raw_arr: [Field; HIDDEN_SIZE_1],
    b2_raw_arr: [Field; HIDDEN_SIZE_2],
    b3_raw_arr: [Field; OUTPUT_SIZE]
) -> pub (Field, Field, Field, Field) {
    let b1_raw: [[Field; HIDDEN_SIZE_1]; 1] = [b1_raw_arr; 1];
    let b2_raw: [[Field; HIDDEN_SIZE_2]; 1] = [b2_raw_arr; 1];
    let b3_raw: [[Field; OUTPUT_SIZE]; 1] = [b3_raw_arr; 1];

    #[allow(unused_variables)]
    let (loss, W1_updated, W2_updated, W3_updated, b1_updated, b2_updated, b3_updated)
    = train_batch(learning_rate, data_train, labels_train, W1_raw, W2_raw, W3_raw, b1_raw, b2_raw, b3_raw);
    
    println(W1_updated);
    println(b1_updated);
    println(W2_updated);
    println(b2_updated);
    println(W3_updated);
    println(b3_updated);

    (learning_rate, loss, 0, 0)
}
*/




/*
// No hash testing main, returns all the updated params (for testing)
fn main(
    learning_rate: pub Field,
    data_train: [[Field; INPUT_SIZE]; BATCH_SIZE],
    labels_train: [Field; BATCH_SIZE],
    W1_raw: [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    W2_raw: [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    W3_raw: [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    b1_raw_arr: [Field; HIDDEN_SIZE_1],
    b2_raw_arr: [Field; HIDDEN_SIZE_2],
    b3_raw_arr: [Field; OUTPUT_SIZE]
) -> pub (
    Field, Field, 
    [[Field; HIDDEN_SIZE_1]; INPUT_SIZE],
    [[Field; HIDDEN_SIZE_2]; HIDDEN_SIZE_1],
    [[Field; OUTPUT_SIZE]; HIDDEN_SIZE_2],
    [Field; HIDDEN_SIZE_1],
    [Field; HIDDEN_SIZE_2],
    [Field; OUTPUT_SIZE]
) {
    let b1_raw: [[Field; HIDDEN_SIZE_1]; 1] = [b1_raw_arr; 1];
    let b2_raw: [[Field; HIDDEN_SIZE_2]; 1] = [b2_raw_arr; 1];
    let b3_raw: [[Field; OUTPUT_SIZE]; 1] = [b3_raw_arr; 1];

    #[allow(unused_variables)]
    let (loss, W1_updated, W2_updated, W3_updated, b1_updated, b2_updated, b3_updated)
    = train_batch(learning_rate, data_train, labels_train, W1_raw, W2_raw, W3_raw, b1_raw, b2_raw, b3_raw);

    (learning_rate, loss, W1_updated, W2_updated, W3_updated, b1_updated[0], b2_updated[0], b3_updated[0])
}
*/