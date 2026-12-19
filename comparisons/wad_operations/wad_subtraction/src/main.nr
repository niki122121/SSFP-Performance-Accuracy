pub type Wad = Field;
use wad::{to_wad, wad_sub};
global N: u32 = 100;

fn main(listA: [Wad; N], listB: [Wad; N]) -> pub [Wad; N] {
    let mut result = [to_wad(0u128); N];
    for i in 0..N {
        result[i] = wad_sub(listA[i], listB[i]);
    }
    result
}
