pub type Wad = Field;
use wad::{wad_add, wad_mul};
global N: u32 = 1000;

fn main(listA: [Wad; N], listB: [Wad; N]) -> pub Wad {
    let mut acc = wad_add(listA[0], listB[0]);
    for i in 1..N {
        let term = wad_add(listA[i], listB[i]);
        acc = wad_mul(acc, term);
    }
    acc
}
