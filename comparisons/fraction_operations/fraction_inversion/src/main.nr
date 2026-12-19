mod fraction;
use fraction::{Fraction, toFraction, invertFraction};
global N: u32 = 100;

fn main(list: [Fraction; N]) -> pub [Fraction; N] {
    let mut result = [toFraction(true, 0, 1); N];
    for i in 0..N {
        result[i] = invertFraction(list[i]);
    }
    result
}
