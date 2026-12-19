use sparq_ieee754::{f64};
global N: u32 = 100;

fn main(list: [f64; N]) -> pub [f64; N] {
    let mut result = [f64::from(0u32); N];
    for i in 0..N {
        result[i] = list[i].sqrt();
    }
    result
}
