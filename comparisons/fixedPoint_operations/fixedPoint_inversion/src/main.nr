use noir_fixed_point::quantized::Quantized;
global N: u32 = 100;

fn main(list: [Quantized; N]) -> pub [Quantized; N] {
    let one = Quantized::new(65536);
    let mut result = [Quantized::zero(); N];
    for i in 0..N {
        result[i] = one / list[i];
    }
    result
}
