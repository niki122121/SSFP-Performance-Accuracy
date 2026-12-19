use sparq_ieee754::{f64};
global N: u32 = 100;

fn main(listA: [f64; N], listB: [f64; N]) -> pub [f64; N] {
    let mut result = [f64::from(0u32); N];
    for i in 0..N {
        result[i] = listA[i] / listB[i];
    }
    result
}
