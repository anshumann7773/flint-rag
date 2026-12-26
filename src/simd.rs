//! The innermost loops of every neural network here.
//!
//! Weights and inputs are 8-bit numbers in blocks of 32, and each block has its own scale, so one
//! very large value only costs precision in its own block.
//!
//! Weights are stored in tiles of 16 rows. Inside a tile, four neighbouring numbers of row 0 come
//! first, then four of row 1, and so on. Modern processors have an instruction that multiplies such
//! groups of four and adds them up, for 4 to 16 rows at once. Nothing has to be added up along a row
//! afterwards, which made this about five times faster than going row by row.

pub const BLOCK: usize = 32;
pub const ROWS: usize = 16;

/// Some of these instructions want one side without a sign. Inputs are then stored with `ZERO`
/// added, and `Tile::extra` takes away what that adds to the sum.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vnni"))]
mod limits {
    pub const ZERO: i32 = 128;
    pub const LARGEST: f32 = 127.0;
}
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
mod limits {
    pub const ZERO: i32 = 64;
    pub const LARGEST: f32 = 63.0;
}
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx512vnni"),
    all(target_arch = "wasm32", target_feature = "relaxed-simd")
)))]
mod limits {
    pub const ZERO: i32 = 0;
    pub const LARGEST: f32 = 127.0;
}
pub use limits::{LARGEST, ZERO};

/// 16 rows of weights. For every block of columns there are 512 weights, 16 scales and 16 times
/// `ZERO` multiplied with the sum of the block.
#[derive(Clone, Copy)]
pub struct Tile<'a> {
    pub weights: &'a [[i8; ROWS * BLOCK]],
    pub scales: &'a [[f32; ROWS]],
    pub extra: &'a [[i32; ROWS]],
}

/// One row of inputs, with a scale for each block.
#[derive(Clone, Copy)]
pub struct Input<'a> {
    pub data: &'a [[u8; BLOCK]],
    pub scales: &'a [f32],
}

/// Multiplies a tile with N rows of inputs: 16 results for each.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vnni"))]
pub fn multiply<const N: usize>(tile: Tile, inputs: [Input; N]) -> [[f32; ROWS]; N] {
    use std::arch::x86_64::*;
    let blocks = check(&tile, &inputs);
    unsafe {
        let mut sums = [_mm512_setzero_ps(); N];
        for b in 0..blocks {
            let weights = tile.weights.as_ptr().add(b).cast::<__m512i>();
            // Two running sums per input, because each addition has to wait for the one before it.
            let mut even = [_mm512_setzero_si512(); N];
            let mut odd = [_mm512_setzero_si512(); N];
            for group in (0..BLOCK / 4).step_by(2) {
                let first = _mm512_loadu_si512(weights.add(group));
                let second = _mm512_loadu_si512(weights.add(group + 1));
                for i in 0..N {
                    let input = inputs[i].data.as_ptr().add(b).cast::<i32>();
                    even[i] = _mm512_dpbusd_epi32(even[i], _mm512_set1_epi32(input.add(group).read_unaligned()), first);
                    odd[i] = _mm512_dpbusd_epi32(odd[i], _mm512_set1_epi32(input.add(group + 1).read_unaligned()), second);
                }
            }
            let scales = _mm512_loadu_ps(tile.scales[b].as_ptr());
            let extra = _mm512_loadu_si512(tile.extra[b].as_ptr().cast());
            for i in 0..N {
                let whole = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(even[i], odd[i]), extra));
                let scale = _mm512_mul_ps(scales, _mm512_set1_ps(inputs[i].scales[b]));
                sums[i] = _mm512_fmadd_ps(whole, scale, sums[i]);
            }
        }
        std::mem::transmute_copy(&sums)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512vnni")))]
pub fn multiply<const N: usize>(tile: Tile, inputs: [Input; N]) -> [[f32; ROWS]; N] {
    use std::arch::x86_64::*;
    let blocks = check(&tile, &inputs);
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut sums = [[_mm256_setzero_ps(); 2]; N];
        for b in 0..blocks {
            let weights = tile.weights.as_ptr().add(b).cast::<__m256i>();
            for i in 0..N {
                let input = inputs[i].data.as_ptr().add(b).cast::<i32>();
                let mut whole = [_mm256_setzero_si256(); 2];
                for group in 0..BLOCK / 4 {
                    let four = _mm256_set1_epi32(input.add(group).read_unaligned());
                    // The sign of the input moves to the weight, because one side must have none.
                    let size = _mm256_abs_epi8(four);
                    for half in 0..2 {
                        let w = _mm256_sign_epi8(_mm256_loadu_si256(weights.add(group * 2 + half)), four);
                        let pairs = _mm256_maddubs_epi16(size, w);
                        whole[half] = _mm256_add_epi32(whole[half], _mm256_madd_epi16(pairs, ones));
                    }
                }
                let input_scale = _mm256_set1_ps(inputs[i].scales[b]);
                for half in 0..2 {
                    let scale = _mm256_mul_ps(_mm256_loadu_ps(tile.scales[b].as_ptr().add(half * 8)), input_scale);
                    sums[i][half] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(whole[half]), scale, sums[i][half]);
                }
            }
        }
        std::mem::transmute_copy(&sums)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
pub fn multiply<const N: usize>(tile: Tile, inputs: [Input; N]) -> [[f32; ROWS]; N] {
    use std::arch::{aarch64::*, asm};
    let blocks = check(&tile, &inputs);
    unsafe {
        let mut sums = [[vdupq_n_f32(0.0); 4]; N];
        for b in 0..blocks {
            let weights = tile.weights.as_ptr().add(b).cast::<i8>();
            let mut whole = [[vdupq_n_s32(0); 4]; N];
            for group in 0..BLOCK / 4 {
                let w: [int8x16_t; 4] = std::array::from_fn(|q| vld1q_s8(weights.add(group * 64 + q * 16)));
                for i in 0..N {
                    let four = vld1q_dup_s32(inputs[i].data.as_ptr().add(b).cast::<i32>().add(group));
                    for q in 0..4 {
                        asm!("sdot {sum:v}.4s, {w:v}.16b, {x:v}.16b", sum = inout(vreg) whole[i][q], w = in(vreg) w[q],
                            x = in(vreg) four, options(pure, nomem, nostack, preserves_flags));
                    }
                }
            }
            for i in 0..N {
                for q in 0..4 {
                    let scale = vmulq_n_f32(vld1q_f32(tile.scales[b].as_ptr().add(q * 4)), inputs[i].scales[b]);
                    sums[i][q] = vfmaq_f32(sums[i][q], vcvtq_f32_s32(whole[i][q]), scale);
                }
            }
        }
        std::mem::transmute_copy(&sums)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn multiply<const N: usize>(tile: Tile, inputs: [Input; N]) -> [[f32; ROWS]; N] {
    use std::arch::wasm32::*;
    let blocks = check(&tile, &inputs);
    unsafe {
        let mut sums = [[f32x4_splat(0.0); 4]; N];
        for b in 0..blocks {
            let weights = tile.weights.as_ptr().add(b).cast::<v128>();
            for i in 0..N {
                let input = inputs[i].data.as_ptr().add(b).cast::<u32>();
                let mut whole = [i32x4_splat(0); 4];
                for group in 0..BLOCK / 4 {
                    let four = v128_load32_splat(input.add(group));
                    for q in 0..4 {
                        whole[q] = add_groups_of_four(whole[q], v128_load(weights.add(group * 4 + q)), four);
                    }
                }
                for q in 0..4 {
                    let extra = v128_load(tile.extra[b].as_ptr().add(q * 4).cast());
                    let scale = f32x4_mul(v128_load(tile.scales[b].as_ptr().add(q * 4).cast()), f32x4_splat(inputs[i].scales[b]));
                    sums[i][q] = f32x4_add(sums[i][q], f32x4_mul(f32x4_convert_i32x4(i32x4_sub(whole[q], extra)), scale));
                }
            }
        }
        std::mem::transmute_copy(&sums)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline(always)]
fn add_groups_of_four(sum: std::arch::wasm32::v128, w: std::arch::wasm32::v128, x: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    std::arch::wasm32::i32x4_relaxed_dot_i8x16_i7x16_add(w, x, sum)
}

/// Browsers without the newer instruction do the same in seven steps.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(target_feature = "relaxed-simd")))]
#[inline(always)]
fn add_groups_of_four(sum: std::arch::wasm32::v128, w: std::arch::wasm32::v128, x: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let low = i32x4_extadd_pairwise_i16x8(i16x8_extmul_low_i8x16(w, x));
    let high = i32x4_extadd_pairwise_i16x8(i16x8_extmul_high_i8x16(w, x));
    let left = i32x4_shuffle::<0, 2, 4, 6>(low, high);
    let right = i32x4_shuffle::<1, 3, 5, 7>(low, high);
    i32x4_add(sum, i32x4_add(left, right))
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"),
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub use multiply_plain as multiply;

/// The same without special instructions. The tests compare every other version with this one.
pub fn multiply_plain<const N: usize>(tile: Tile, inputs: [Input; N]) -> [[f32; ROWS]; N] {
    let blocks = check(&tile, &inputs);
    let mut sums = [[0f32; ROWS]; N];
    for (sums, input) in sums.iter_mut().zip(inputs) {
        for b in 0..blocks {
            for (row, sum) in sums.iter_mut().enumerate() {
                let whole: i32 = (0..BLOCK).map(|i| {
                    let weight = tile.weights[b][i / 4 * 4 * ROWS + row * 4 + i % 4];
                    weight as i32 * if ZERO == 0 { input.data[b][i] as i8 as i32 } else { input.data[b][i] as i32 }
                }).sum();
                *sum += (whole - tile.extra[b][row]) as f32 * (tile.scales[b][row] * input.scales[b]);
            }
        }
    }
    sums
}

fn check(tile: &Tile, inputs: &[Input]) -> usize {
    let blocks = tile.weights.len();
    assert!(tile.scales.len() == blocks && tile.extra.len() == blocks);
    assert!(inputs.iter().all(|i| i.data.len() == blocks && i.scales.len() == blocks));
    blocks
}

/// Combines a row to one number, 32 lanes side by side, so that the compiler can use whatever vector
/// instructions the machine has.
#[inline(always)]
fn reduce(a: &[f32], b: &[f32], start: f32, step: impl Fn(f32, f32, f32) -> f32, join: impl Fn(f32, f32) -> f32) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut lanes = [start; 32];
    let (a_groups, a_rest) = a.as_chunks::<32>();
    let (b_groups, b_rest) = b.as_chunks::<32>();
    for (a, b) in a_groups.iter().zip(b_groups) {
        for i in 0..32 {
            lanes[i] = step(lanes[i], a[i], b[i]);
        }
    }
    let rest = a_rest.iter().zip(b_rest).fold(start, |r, (a, b)| step(r, *a, *b));
    // Join the two halves, then the halves of that, until one number is left.
    for half in [16, 8, 4, 2, 1] {
        for i in 0..half {
            lanes[i] = join(lanes[i], lanes[i + half]);
        }
    }
    join(lanes[0], rest)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    reduce(a, b, 0.0, |sum, a, b| a.mul_add_if_fast(b, sum), |a, b| a + b)
}

pub fn sum(row: &[f32]) -> f32 {
    reduce(row, row, 0.0, |sum, v, _| sum + v, |a, b| a + b)
}

pub fn largest(row: &[f32]) -> f32 {
    let larger = |a: f32, b: f32| if a > b { a } else { b };
    reduce(row, row, f32::NEG_INFINITY, |top, v, _| larger(top, v), larger)
}

/// Adds up rows, each multiplied with its own weight. `rows` holds one after the other.
pub fn mix(weights: &[f32], rows: &[f32], out: &mut [f32]) {
    let width = out.len();
    assert_eq!(rows.len(), weights.len() * width);
    let (fours, rest) = weights.as_chunks::<4>();
    // Four rows at once, so that the result is loaded and stored less often.
    for (w, rows) in fours.iter().zip(rows.chunks_exact(4 * width)) {
        let (a, b) = rows.split_at(2 * width);
        let ((a, b), (c, d)) = (a.split_at(width), b.split_at(width));
        for ((((o, a), b), c), d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            *o = a.mul_add_if_fast(w[0], b.mul_add_if_fast(w[1], c.mul_add_if_fast(w[2], d.mul_add_if_fast(w[3], *o))));
        }
    }
    for (w, row) in rest.iter().zip(rows[fours.len() * 4 * width..].chunks_exact(width)) {
        add_scaled(out, row, *w);
    }
}

trait MulAdd {
    fn mul_add_if_fast(self, b: f32, c: f32) -> f32;
}

impl MulAdd for f32 {
    /// `self * b + c`. In one step if the machine can do that, because otherwise it is very slow.
    #[inline(always)]
    fn mul_add_if_fast(self, b: f32, c: f32) -> f32 {
        if cfg!(any(target_feature = "fma", target_arch = "aarch64")) { self.mul_add(b, c) } else { self * b + c }
    }
}

/// `sum += x * factor`
pub fn add_scaled(sum: &mut [f32], x: &[f32], factor: f32) {
    for (s, x) in sum.iter_mut().zip(x) {
        *s = x.mul_add_if_fast(factor, *s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(weights: &[[i8; ROWS * BLOCK]], data: &[Vec<[u8; BLOCK]>; 4]) {
        let blocks = weights.len();
        let scales: Vec<[f32; ROWS]> = (0..blocks).map(|b| std::array::from_fn(|r| 0.01 + (b * r) as f32 * 0.003)).collect();
        let extra: Vec<[i32; ROWS]> = weights.iter().map(|w| {
            std::array::from_fn(|r| ZERO * (0..BLOCK).map(|i| w[i / 4 * 4 * ROWS + r * 4 + i % 4] as i32).sum::<i32>())
        }).collect();
        let tile = Tile { weights, scales: &scales, extra: &extra };
        let input_scales = vec![0.5; blocks];
        let inputs: [Input; 4] = std::array::from_fn(|i| Input { data: &data[i], scales: &input_scales });
        let plain = multiply_plain(tile, inputs);
        for (fast, plain) in multiply(tile, inputs).as_flattened().iter().zip(plain.as_flattened()) {
            assert!((fast - plain).abs() <= 1e-3 * plain.abs().max(100.0), "{fast} {plain}");
        }
        assert_eq!(multiply(tile, [inputs[2]])[0], multiply(tile, inputs)[2]);
    }

    #[test]
    fn fast_version_matches_plain_version() {
        let mut random = crate::math::Random::new(1);
        let mut value = move |largest: i32| (random.next() % (2 * largest as u64 + 1)) as i32 - largest;
        let largest = LARGEST as i32;
        let weights: Vec<[i8; ROWS * BLOCK]> = (0..5).map(|_| std::array::from_fn(|_| value(127) as i8)).collect();
        let data = std::array::from_fn(|_| (0..5).map(|_| std::array::from_fn(|_| (value(largest) + ZERO) as u8)).collect());
        compare(&weights, &data);
        // The largest values there are must not overflow.
        for (w, x) in [(127, largest), (-128, largest), (127, -largest), (-127, -largest)] {
            compare(&[[w; ROWS * BLOCK]; 3], &std::array::from_fn(|_| vec![[(x + ZERO) as u8; BLOCK]; 3]));
        }
    }

    #[test]
    fn mixing_adds_up_all_rows() {
        let mut out = [1.0; 3];
        mix(&[1.0, 2.0, 3.0, 4.0, 5.0], &(0..15).map(|i| i as f32).collect::<Vec<_>>(), &mut out);
        assert_eq!(out, [121.0, 136.0, 151.0]);
    }

    #[test]
    fn rows_of_any_length() {
        for len in 0..100 {
            let row: Vec<f32> = (0..len).map(|i| i as f32 - 20.0).collect();
            assert_eq!(sum(&row), row.iter().sum::<f32>());
            assert_eq!(dot(&row, &row), row.iter().map(|v| v * v).sum::<f32>());
            assert_eq!(largest(&row), row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        }
    }
}
