//! Gives every passage a place in a 3D picture.
//!
//! Every passage pulls the ones closest in meaning towards it and pushes away some random others.
//! After a few hundred rounds, passages about the same thing stand together.

use crate::hnsw::{MeaningIndex, Seen};
use crate::math::Random;

const ROUNDS: usize = 300;
/// In the first rounds the pull is stronger, so that groups find together before they spread out.
const GATHERING: usize = 100;
/// Friends closer than this (squared) move apart again, so that a group is a cloud and not a dot.
const REST: f32 = 1.0;
const PULLS: usize = 8;
const PUSHES: usize = 6;

pub fn places(index: &MeaningIndex) -> Vec<[f32; 3]> {
    let count = index.len();
    let (mut random, mut seen) = (Random::new(2), Seen::default());
    let friends: Vec<Vec<(u32, f32)>> =
        (0..count as u32).map(|p| index.search(index.vector(p), PULLS + 1, 40, &mut seen, None)).collect();
    let mut places: Vec<[f32; 3]> = (0..count).map(|_| std::array::from_fn(|_| random.unit() as f32 * 20.0 - 10.0)).collect();
    for round in 0..ROUNDS {
        let step = 0.8 * (1.0 - round as f32 / ROUNDS as f32);
        for i in 0..count {
            for &(other, _) in &friends[i] {
                let (away, distance) = between(&places, i, other as usize);
                let strength = if round < GATHERING { 1.6 } else { 0.6 };
                let pull = -step * 0.5 * strength * (distance - REST) / (1.0 + distance * distance);
                shift(&mut places, i, other as usize, away, pull);
            }
            for _ in 0..PUSHES {
                let other = random.next() as usize % count;
                let (away, distance) = between(&places, i, other);
                let push = step * 4.0 / ((1.0 + distance) * (1.0 + distance));
                shift(&mut places, i, other, away, push);
            }
        }
    }
    let middle: [f32; 3] = std::array::from_fn(|d| places.iter().map(|p| p[d]).sum::<f32>() / count.max(1) as f32);
    places.iter_mut().for_each(|p| (0..3).for_each(|d| p[d] -= middle[d]));
    // The size is chosen so that nine out of ten passages are inside a ball with radius 1.
    let mut distances: Vec<f32> = places.iter().map(|p| p.iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
    distances.sort_by(f32::total_cmp);
    let size = distances.get(count * 9 / 10).copied().unwrap_or(1.0).max(1e-6);
    places.iter_mut().flatten().for_each(|v| *v /= size);
    places
}

/// The way from one passage to another, and its length squared.
fn between(places: &[[f32; 3]], a: usize, b: usize) -> ([f32; 3], f32) {
    let way: [f32; 3] = std::array::from_fn(|d| places[a][d] - places[b][d]);
    (way, way.iter().map(|v| v * v).sum())
}

fn shift(places: &mut [[f32; 3]], a: usize, b: usize, way: [f32; 3], strength: f32) {
    for d in 0..3 {
        let change = (way[d] * strength).clamp(-1.0, 1.0);
        places[a][d] += change;
        places[b][d] -= change;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::Seen;

    #[test]
    fn two_topics_stand_apart() {
        let (mut index, mut seen, mut random) = (MeaningIndex::new(8, 50), Seen::default(), Random::new(4));
        for i in 0..200 {
            let mut v: Vec<f32> = (0..8).map(|_| random.unit() as f32 * 0.5).collect();
            v[i % 2] += 2.0;
            crate::math::normalize(&mut v);
            index.add(&v, &mut seen);
        }
        let places = places(&index);
        let distance = |a: usize, b: usize| between(&places, a, b).1.sqrt();
        let same: f32 = (2..102).map(|i| distance(i, i + 2)).sum();
        let other: f32 = (2..102).map(|i| distance(i, i + 1)).sum();
        assert!(other > 1.5 * same, "{same} {other}");
        assert!(super::places(&MeaningIndex::new(8, 50)).is_empty());
    }
}
