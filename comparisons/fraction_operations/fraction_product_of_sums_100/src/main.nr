mod fraction;
use fraction::{Fraction, addFraction, multiplyFraction};
global N: u32 = 100;

fn main(listA: [Fraction; N], listB: [Fraction; N]) -> pub Fraction {
    let mut acc = addFraction(listA[0], listB[0]);
    for i in 1..N {
        let term = addFraction(listA[i], listB[i]);
        acc = multiplyFraction(acc, term);
    }
    acc
}
