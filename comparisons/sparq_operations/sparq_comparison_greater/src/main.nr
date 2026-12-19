use sparq_ieee754::{f64};
global N: u32 = 100;

fn main(listA: [f64; N], listB: [f64; N]) -> pub [bool; N] {
    let mut result = [false; N];
    for i in 0..N {
        result[i] = listA[i].gt(listB[i]);
    }
    result
}
