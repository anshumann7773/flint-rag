//! Search by meaning. Finds the closest vectors without comparing with all of them.
//!
//! This is the graph of Malkov and Yashunin (2016), called HNSW. Every passage is a point that knows
//! some points close to it. A search walks from neighbour to neighbour, always closer to the
//! question. A few points are also on higher levels with longer links, which work like motorways:
//! the search starts at the top, gets near the goal fast, and goes down for the last part.

use crate::math::Random;
use crate::simd::dot;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Links per point on the higher levels. The lowest level has twice as many.
const LINKS: usize = 16;
const NEAR: usize = 2 * LINKS;

#[derive(Clone, Copy, PartialEq, Debug)]
struct Found {
    closeness: f32,
    point: u32,
}

impl Eq for Found {}

impl Ord for Found {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.closeness.total_cmp(&other.closeness).then(other.point.cmp(&self.point))
    }
}

impl PartialOrd for Found {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// One step of a search, to draw it: on which level, from which point, to which point.
pub type Step = (u32, u32, u32);

pub struct MeaningIndex {
    width: usize,
    vectors: Vec<f32>,
    /// `links[level]` holds a fixed number of places for each point, `counts[level]` how many are used.
    /// Points that are not on a level have none.
    links: Vec<Vec<u32>>,
    counts: Vec<Vec<u8>>,
    entry: u32,
    effort: usize,
    random: Random,
}

/// Remembers which points a search has seen. Kept between searches, because clearing it takes time.
#[derive(Default)]
pub struct Seen {
    marks: Vec<u32>,
    round: u32,
    /// How many points the last search was compared with.
    pub compared: usize,
}

impl Seen {
    fn begin(&mut self, points: usize) {
        self.marks.resize(points, 0);
        self.round = self.round.wrapping_add(1);
        if self.round == 0 {
            self.marks.fill(0);
            self.round = 1;
        }
    }

    fn is_new(&mut self, point: u32) -> bool {
        std::mem::replace(&mut self.marks[point as usize], self.round) != self.round
    }
}

impl MeaningIndex {
    /// `effort` is how many candidates are kept while adding a point. More gives a better graph.
    pub fn new(width: usize, effort: usize) -> Self {
        MeaningIndex { width, vectors: vec![], links: vec![], counts: vec![], entry: 0, effort, random: Random::new(1) }
    }

    pub fn len(&self) -> usize {
        self.vectors.len() / self.width
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    pub fn levels(&self) -> usize {
        self.links.len()
    }

    /// How many points a level has.
    pub fn on_level(&self, level: usize) -> usize {
        self.counts[level].iter().filter(|&&n| n > 0).count()
    }

    pub fn vector(&self, point: u32) -> &[f32] {
        &self.vectors[point as usize * self.width..][..self.width]
    }

    /// The points that this point is linked to on one level.
    pub fn neighbours(&self, level: usize, point: u32) -> &[u32] {
        let places = if level == 0 { NEAR } else { LINKS };
        let start = point as usize * places;
        self.counts[level].get(point as usize).map_or(&[], |&n| &self.links[level][start..start + n as usize])
    }

    fn set_neighbours(&mut self, level: usize, point: u32, new: &[u32]) {
        let places = if level == 0 { NEAR } else { LINKS };
        self.links[level][point as usize * places..][..new.len()].copy_from_slice(new);
        self.counts[level][point as usize] = new.len() as u8;
    }

    /// Adds the next point. The vector must have length 1.
    pub fn add(&mut self, vector: &[f32], seen: &mut Seen) {
        assert_eq!(vector.len(), self.width);
        let point = self.len() as u32;
        self.vectors.extend(vector);
        // Each level has about one sixteenth of the points of the level below it.
        let top = (-(1.0 - self.random.unit()).ln() / (LINKS as f64).ln()) as usize;
        let old_levels = self.levels();
        for level in 0..=top.max(old_levels.saturating_sub(1)) {
            if level == self.levels() {
                self.links.push(vec![]);
                self.counts.push(vec![]);
            }
            if level <= top {
                let places = if level == 0 { NEAR } else { LINKS };
                self.links[level].resize((point as usize + 1) * places, 0);
                self.counts[level].resize(point as usize + 1, 0);
            }
        }
        if old_levels == 0 {
            return;
        }

        let mut start = Found { closeness: dot(vector, self.vector(self.entry)), point: self.entry };
        for level in (top + 1..old_levels).rev() {
            start = self.walk(level, vector, start, &mut None);
        }
        let mut starts = vec![start];
        for level in (0..=top.min(old_levels - 1)).rev() {
            starts = self.explore(level, vector, &starts, self.effort, seen, &mut None);
            let chosen = self.spread(&starts, LINKS);
            self.set_neighbours(level, point, &chosen);
            let places = if level == 0 { NEAR } else { LINKS };
            for other in chosen {
                let mut theirs = self.neighbours(level, other).to_vec();
                theirs.push(point);
                if theirs.len() > places {
                    let from = self.vector(other);
                    let mut rated: Vec<Found> =
                        theirs.iter().map(|&p| Found { closeness: dot(from, self.vector(p)), point: p }).collect();
                    rated.sort_by(|a, b| b.cmp(a));
                    theirs = self.spread(&rated, places);
                }
                self.set_neighbours(level, other, &theirs);
            }
        }
        if top >= old_levels {
            self.entry = point;
        }
    }

    /// Chooses links that lead in different directions: a candidate is skipped when it is closer to
    /// an already chosen point than to the new one, because it can be reached through that point.
    fn spread(&self, sorted: &[Found], count: usize) -> Vec<u32> {
        let mut chosen: Vec<u32> = vec![];
        for candidate in sorted {
            if chosen.len() == count {
                break;
            }
            let own = self.vector(candidate.point);
            if chosen.iter().all(|&c| dot(own, self.vector(c)) < candidate.closeness) {
                chosen.push(candidate.point);
            }
        }
        chosen
    }

    /// Goes to the closest neighbour until no neighbour is closer.
    fn walk(&self, level: usize, goal: &[f32], mut at: Found, steps: &mut Option<&mut Vec<Step>>) -> Found {
        loop {
            let options = self.neighbours(level, at.point).iter();
            let best = options.map(|&p| Found { closeness: dot(goal, self.vector(p)), point: p }).max();
            match best {
                Some(best) if best.closeness > at.closeness => {
                    if let Some(steps) = steps {
                        steps.push((level as u32, at.point, best.point));
                    }
                    at = best;
                }
                _ => return at,
            }
        }
    }

    /// Walks in all promising directions and keeps the `keep` closest points, closest first.
    fn explore(
        &self,
        level: usize,
        goal: &[f32],
        starts: &[Found],
        keep: usize,
        seen: &mut Seen,
        steps: &mut Option<&mut Vec<Step>>,
    ) -> Vec<Found> {
        seen.begin(self.len());
        let mut open: BinaryHeap<Found> = BinaryHeap::with_capacity(keep * 2);
        // The worst one is on top, so that it can be thrown out quickly.
        let mut best: BinaryHeap<Reverse<Found>> = BinaryHeap::with_capacity(keep + 1);
        for &start in starts {
            seen.is_new(start.point);
            open.push(start);
            best.push(Reverse(start));
        }
        while let Some(at) = open.pop() {
            if best.len() >= keep && at.closeness < best.peek().unwrap().0.closeness {
                break;
            }
            for &point in self.neighbours(level, at.point) {
                if !seen.is_new(point) {
                    continue;
                }
                seen.compared += 1;
                let found = Found { closeness: dot(goal, self.vector(point)), point };
                if best.len() < keep || found > best.peek().unwrap().0 {
                    open.push(found);
                    best.push(Reverse(found));
                    if best.len() > keep {
                        best.pop();
                    }
                    if let Some(steps) = steps {
                        steps.push((level as u32, at.point, point));
                    }
                }
            }
        }
        best.into_sorted_vec().into_iter().map(|r| r.0).collect()
    }

    /// The points closest to `goal` with their closeness, closest first. More `effort` finds more of
    /// the right ones and takes longer.
    pub fn search(
        &self,
        goal: &[f32],
        count: usize,
        effort: usize,
        seen: &mut Seen,
        mut steps: Option<&mut Vec<Step>>,
    ) -> Vec<(u32, f32)> {
        if self.is_empty() {
            return vec![];
        }
        let mut at = Found { closeness: dot(goal, self.vector(self.entry)), point: self.entry };
        seen.compared = 1;
        for level in (1..self.levels()).rev() {
            seen.compared += self.neighbours(level, at.point).len();
            at = self.walk(level, goal, at, &mut steps);
        }
        let mut found = self.explore(0, goal, &[at], effort.max(count), seen, &mut steps);
        found.truncate(count);
        found.into_iter().map(|f| (f.point, f.closeness)).collect()
    }

    /// Compares with every point. Slow and always right.
    pub fn search_all(&self, goal: &[f32], count: usize) -> Vec<(u32, f32)> {
        let mut all: Vec<Found> =
            (0..self.len() as u32).map(|p| Found { closeness: dot(goal, self.vector(p)), point: p }).collect();
        all.sort_by(|a, b| b.cmp(a));
        all.into_iter().take(count).map(|f| (f.point, f.closeness)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vectors(count: usize, width: usize) -> Vec<Vec<f32>> {
        let mut random = Random::new(5);
        (0..count).map(|_| {
            let mut v: Vec<f32> = (0..width).map(|_| random.unit() as f32 - 0.5).collect();
            crate::math::normalize(&mut v);
            v
        }).collect()
    }

    #[test]
    fn finds_nearly_everything() {
        let points = vectors(3000, 16);
        let (mut index, mut seen) = (MeaningIndex::new(16, 100), Seen::default());
        points.iter().for_each(|v| index.add(v, &mut seen));
        let mut right = 0;
        for goal in vectors(3100, 16).iter().skip(3000) {
            let exact = index.search_all(goal, 10);
            let found = index.search(goal, 10, 100, &mut seen, None);
            assert!(found.is_sorted_by(|a, b| a.1 >= b.1));
            right += exact.iter().filter(|e| found.contains(e)).count();
        }
        assert!(right >= 980, "{right} of 1000");
        assert_eq!(index.search(&points[7], 1, 50, &mut seen, None)[0].0, 7);
    }

    #[test]
    fn small_and_repeated_input() {
        let (mut index, mut seen) = (MeaningIndex::new(4, 50), Seen::default());
        assert!(index.search(&[1.0, 0.0, 0.0, 0.0], 3, 10, &mut seen, None).is_empty());
        for _ in 0..200 {
            index.add(&[1.0, 0.0, 0.0, 0.0], &mut seen);
        }
        assert_eq!(index.search(&[1.0, 0.0, 0.0, 0.0], 3, 10, &mut seen, None).len(), 3);
    }
}
