mod zkfloat;
use zkfloat::{Float, divFloats};
global N: u32 = 100;

fn main(list: [Float; N]) -> pub [Float; N] {
    let one = Float { sign: 0, mantissa: 1, exponent: 100 };
    let mut result = [Float { sign: 0, mantissa: 0, exponent: 100 }; N];
    for i in 0..N {
        result[i] = divFloats(one, list[i]);
    }
    result
}
