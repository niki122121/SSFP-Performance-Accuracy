use noir_fixed_point::quantized::Quantized;
global N: u32 = 1000;

fn main(listA: [Quantized; N], listB: [Quantized; N]) -> pub Quantized {
    let mut acc = listA[0] * listB[0];
    for i in 1..N {
        let term = listA[i] * listB[i];
        acc = acc + term;
    }
    acc
}
