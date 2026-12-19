mod fraction;
use fraction::{Fraction, toFraction, addFraction};
global N: u32 = 100;

fn main(listA: [Fraction; N], listB: [Fraction; N]) -> pub [Fraction; N] {
    let mut result = [toFraction(true, 0, 1); N];
    for i in 0..N {
        result[i] = addFraction(listA[i], listB[i]);
    }
    result
}
