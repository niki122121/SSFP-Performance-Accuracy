mod fraction;
use fraction::{Fraction, compareFraction};
global N: u32 = 100;

fn main(listA: [Fraction; N], listB: [Fraction; N]) -> pub [bool; N] {
    let mut result = [false; N];
    for i in 0..N {
        result[i] = compareFraction(listA[i], listB[i]) == 1;
    }
    result
}
