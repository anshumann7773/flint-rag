//! A matrix of 8-bit weights, and the multiplication that everything else is built on.

use crate::math::ROUND;
use crate::pool::{self, Slots};
use crate::simd::{self, BLOCK, Input, LARGEST, ROWS, Tile, ZERO};

/// Weights in tiles of 16 rows and blocks of 32 columns, see `simd.rs`. What is missing to a whole
/// tile or block is filled with zeros.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    weights: Vec<[i8; ROWS * BLOCK]>,
    scales: Vec<[f32; ROWS]>,
    extra: Vec<[i32; ROWS]>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let count = rows.div_ceil(ROWS) * cols.div_ceil(BLOCK);
        let (weights, scales) = (vec![[0; ROWS * BLOCK]; count], vec![[0.0; ROWS]; count]);
        Matrix { rows, cols, weights, scales, extra: vec![[0; ROWS]; count] }
    }

    pub fn from_floats(rows: usize, cols: usize, values: &[f32]) -> Self {
        assert_eq!(values.len(), rows * cols);
        let mut matrix = Matrix::zeros(rows, cols);
        for (r, row) in values.chunks_exact(cols).enumerate() {
            for (b, block) in row.chunks(BLOCK).enumerate() {
                let mut values = [0.0; BLOCK];
                values[..block.len()].copy_from_slice(block);
                matrix.set_block_of_floats(r, b, &values);
            }
        }
        matrix
    }

    pub fn set_block_of_floats(&mut self, row: usize, block: usize, values: &[f32; BLOCK]) {
        let (scale, inverse) = scale_of(values, 127.0);
        self.set_block(row, block, &values.map(|v| (v * inverse).round_ties_even() as i8), scale);
    }

    pub fn set_block(&mut self, row: usize, block: usize, whole: &[i8; BLOCK], scale: f32) {
        let (at, r) = (row / ROWS * self.cols.div_ceil(BLOCK) + block, row % ROWS);
        for (group, four) in whole.as_chunks::<4>().0.iter().enumerate() {
            self.weights[at][(group * ROWS + r) * 4..][..4].copy_from_slice(four);
        }
        self.scales[at][r] = scale;
        self.extra[at][r] = ZERO * whole.iter().map(|&w| w as i32).sum::<i32>();
    }

    pub fn block(&self, row: usize, block: usize) -> ([i8; BLOCK], f32) {
        let (at, r) = (row / ROWS * self.cols.div_ceil(BLOCK) + block, row % ROWS);
        (std::array::from_fn(|i| self.weights[at][(i / 4 * ROWS + r) * 4 + i % 4]), self.scales[at][r])
    }

    /// One row as ordinary numbers. Used to look up what a word means to the model.
    pub fn row_as_floats(&self, row: usize, out: &mut [f32]) {
        for (b, out) in out.chunks_mut(BLOCK).enumerate() {
            let (whole, scale) = self.block(row, b);
            out.iter_mut().zip(whole).for_each(|(o, w)| *o = w as f32 * scale);
        }
    }

    fn tile(&self, number: usize) -> Tile<'_> {
        let blocks = self.cols.div_ceil(BLOCK);
        let range = number * blocks..(number + 1) * blocks;
        Tile { weights: &self.weights[range.clone()], scales: &self.scales[range.clone()], extra: &self.extra[range] }
    }

    /// Multiplies every row of `x` with this matrix. `x` holds rows of `cols` numbers, the result
    /// has one row of `rows` numbers for each of them.
    pub fn apply(&self, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let count = x.len() / self.cols;
        assert_eq!(x.len(), count * self.cols);
        let inputs = Inputs::new(x, self.cols);
        let mut out = vec![0f32; count * self.rows];
        let slots = Slots::new(&mut out);
        // Each task gets several tiles in a row, because memory is read fastest in order.
        let tiles = self.rows.div_ceil(ROWS);
        let each = tiles.div_ceil(32);
        pool::run(tiles.div_ceil(each), |task| for number in task * each..((task + 1) * each).min(tiles) {
            let tile = self.tile(number);
            let rows = number * ROWS..((number + 1) * ROWS).min(self.rows);
            let write = |i: usize, sums: &[f32; ROWS]| {
                // Every tile owns its own columns of the result.
                let out = unsafe { slots.part(i * self.rows + rows.start, rows.len()) };
                out.copy_from_slice(&sums[..rows.len()]);
                if let Some(bias) = bias {
                    out.iter_mut().zip(&bias[rows.clone()]).for_each(|(o, b)| *o += b);
                }
            };
            // Four at once, because the weights then have to be loaded only once for all of them.
            let fours = count / 4 * 4;
            for first in (0..fours).step_by(4) {
                let sums = simd::multiply(tile, std::array::from_fn::<_, 4, _>(|i| inputs.row(first + i)));
                sums.iter().enumerate().for_each(|(i, sums)| write(first + i, sums));
            }
            for i in fours..count {
                write(i, &simd::multiply(tile, [inputs.row(i)])[0]);
            }
        });
        out
    }
}

/// Rows of inputs, rounded to 8 bits.
struct Inputs {
    data: Vec<[u8; BLOCK]>,
    scales: Vec<f32>,
    blocks: usize,
}

impl Inputs {
    fn new(x: &[f32], cols: usize) -> Self {
        let blocks = cols.div_ceil(BLOCK);
        let count = x.len() / cols * blocks;
        let mut inputs = Inputs { data: vec![[ZERO as u8; BLOCK]; count], scales: vec![0.0; count], blocks };
        let rows = inputs.data.chunks_exact_mut(blocks).zip(inputs.scales.chunks_exact_mut(blocks));
        for (row, (data, scales)) in x.chunks_exact(cols).zip(rows) {
            for ((values, data), scale) in row.chunks(BLOCK).zip(data).zip(scales) {
                let inverse;
                (*scale, inverse) = scale_of(values, LARGEST);
                let add = ROUND + ZERO as f32;
                data.iter_mut().zip(values).for_each(|(d, v)| *d = (v * inverse + add).to_bits() as u8);
            }
        }
        inputs
    }

    fn row(&self, r: usize) -> Input<'_> {
        let range = r * self.blocks..(r + 1) * self.blocks;
        Input { data: &self.data[range.clone()], scales: &self.scales[range] }
    }
}

/// The scale with which the largest value just fits, and one divided by it.
fn scale_of(values: &[f32], limit: f32) -> (f32, f32) {
    let largest = values.iter().fold(0f32, |m, v| if v.abs() > m { v.abs() } else { m });
    if largest > 0.0 { (largest / limit, limit / largest) } else { (0.0, 0.0) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplication_is_close_to_exact() {
        let mut random = crate::math::Random::new(7);
        let (rows, cols, count) = (50, 100, 7);
        let w: Vec<f32> = (0..rows * cols).map(|_| random.unit() as f32 - 0.5).collect();
        let x: Vec<f32> = (0..count * cols).map(|_| random.unit() as f32 - 0.5).collect();
        let bias: Vec<f32> = (0..rows).map(|i| i as f32).collect();
        let got = Matrix::from_floats(rows, cols, &w).apply(&x, Some(&bias));
        for i in 0..count {
            for r in 0..rows {
                let exact = crate::simd::dot(&w[r * cols..][..cols], &x[i * cols..][..cols]) + bias[r];
                assert!((got[i * rows + r] - exact).abs() < 0.03);
            }
        }
    }
}
