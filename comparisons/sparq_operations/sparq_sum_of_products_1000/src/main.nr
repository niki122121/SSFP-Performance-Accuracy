use sparq_ieee754::{f64};
global N: u32 = 1000;

fn main(listA: [f64; N], listB: [f64; N]) -> pub f64 {
    let mut acc = listA[0] * listB[0];
    for i in 1..N {
        let term = listA[i] * listB[i];
        acc = acc + term;
    }
    acc
}
