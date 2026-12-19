use noir_fixed_point::quantized::Quantized;
global N: u32 = 100;

fn main(listA: [Quantized; N], listB: [Quantized; N]) -> pub [Quantized; N] {
    let mut result = [Quantized::zero(); N];
    for i in 0..N {
        result[i] = listA[i] * listB[i];
    }
    result
}
