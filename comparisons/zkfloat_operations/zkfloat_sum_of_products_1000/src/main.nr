mod zkfloat;
use zkfloat::{Float, addFloats, mulFloats};
global N: u32 = 1000;

fn main(listA: [Float; N], listB: [Float; N]) -> pub Float {
    let mut acc = mulFloats(listA[0], listB[0]);
    for i in 1..N {
        let term = mulFloats(listA[i], listB[i]);
        acc = addFloats(acc, term);
    }
    acc
}
