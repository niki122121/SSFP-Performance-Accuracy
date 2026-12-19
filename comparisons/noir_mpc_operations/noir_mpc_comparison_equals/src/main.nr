use noir_mpc_ml::quantized::Quantized;
global N: u32 = 100;

fn main(listA: [Quantized; N], listB: [Quantized; N]) -> pub [bool; N] {
    let mut result = [false; N];
    for i in 0..N {
        result[i] = listA[i].x == listB[i].x;
    }
    result
}
