mod zkfloat;
use zkfloat::{Float, subFloats};
global N: u32 = 100;

fn main(listA: [Float; N], listB: [Float; N]) -> pub [Float; N] {
    let mut result = [Float { sign: 0, mantissa: 0, exponent: 100 }; N];
    for i in 0..N {
        result[i] = subFloats(listA[i], listB[i]);
    }
    result
}
