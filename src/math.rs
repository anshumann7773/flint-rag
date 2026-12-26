//! Small mathematical functions, written so that the compiler can run them on many numbers at once.

use crate::simd::{dot, largest, sum};

/// Adding this number leaves no room for digits after the point, so it rounds to a whole number,
/// which then stands in the lowest bits. Much faster than an ordinary conversion.
pub const ROUND: f32 = 12_582_912.0;

/// e^x with an error below one in a million: 2^k from the bits of the number, the rest from a polynomial.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.max(-87.0).min(88.0);
    let rounded = x * std::f32::consts::LOG2_E + ROUND;
    let k = rounded - ROUND;
    let r = x - k * 0.693_359_4 + k * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_57 + r * (0.041_665_79 + r * (0.008_333_16 + r * 0.001_393_2)))));
    p * f32::from_bits((rounded.to_bits() << 23).wrapping_add(1.0f32.to_bits()))
}

pub fn softmax(row: &mut [f32]) {
    let top = largest(row);
    row.iter_mut().for_each(|v| *v = exp(*v - top));
    let shrink = 1.0 / sum(row);
    row.iter_mut().for_each(|v| *v *= shrink);
}

/// The activation function of BERT. The error function inside is formula 7.1.26 of Abramowitz and Stegun.
pub fn gelu(row: &mut [f32]) {
    for v in row {
        let x = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * x);
        let p = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
        let erf = 1.0 - p * exp(-x * x);
        *v = 0.5 * (*v + v.abs() * erf);
    }
}

pub fn layer_norm(row: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = row.len() as f32;
    let mean = sum(row) / n;
    row.iter_mut().for_each(|v| *v -= mean);
    let variance = dot(row, row) / n;
    let scale = 1.0 / (variance + eps).sqrt();
    for ((v, w), b) in row.iter_mut().zip(weight).zip(bias) {
        *v = *v * scale * w + b;
    }
}

pub fn rms_norm(row: &mut [f32], weight: &[f32], eps: f32) {
    let scale = 1.0 / (dot(row, row) / row.len() as f32 + eps).sqrt();
    for (v, w) in row.iter_mut().zip(weight) {
        *v *= scale * w;
    }
}

/// Scales a vector to length 1, so that a dot product is the cosine of the angle.
pub fn normalize(row: &mut [f32]) {
    let length = dot(row, row).sqrt().max(1e-12);
    row.iter_mut().for_each(|v| *v /= length);
}

/// A small random number generator (SplitMix64). The same seed always gives the same index.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Random(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Between 0 (included) and 1 (excluded).
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close() {
        for i in -8000..8000 {
            let x = i as f32 / 100.0;
            let right = (x as f64).exp();
            assert!((exp(x) as f64 / right - 1.0).abs() < 2e-6, "{x}");
        }
        assert!(exp(-1000.0) < 1e-37);
    }

    #[test]
    fn softmax_survives_large_numbers() {
        let mut row = [1000.0, 1000.0, -1000.0];
        softmax(&mut row);
        assert!((row[0] - 0.5).abs() < 1e-6 && row[2] < 1e-6);
    }

    #[test]
    fn gelu_known_values() {
        let mut row = [0.0, 1.0, -1.0, 5.0];
        gelu(&mut row);
        for (got, right) in row.iter().zip([0.0, 0.841_344_7, -0.158_655_3, 4.999_998_6]) {
            assert!((got - right).abs() < 1e-5, "{got} {right}");
        }
    }
}
