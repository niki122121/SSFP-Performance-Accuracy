pub type Wad = Field;
use wad::{to_wad, wad_div};
global N: u32 = 100;

fn main(list: [Wad; N]) -> pub [Wad; N] {
    let one = to_wad(1u128);
    let mut result = [to_wad(0u128); N];
    for i in 0..N {
        result[i] = wad_div(one, list[i]);
    }
    result
}
