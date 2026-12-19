pub type Wad = Field;
global N: u32 = 100;

fn main(listA: [Wad; N], listB: [Wad; N]) -> pub [bool; N] {
    let mut result = [false; N];
    for i in 0..N {
        result[i] = listA[i] == listB[i];
    }
    result
}
