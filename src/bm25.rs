//! Search by words. For each word there is a list of the passages that contain it.
//!
//! BM25 gives a passage points for every word of the question it contains. Rare words count more,
//! repeating a word helps less each time, and long passages get no advantage from their length.

use crate::stem::stem;
use std::collections::HashMap;

/// How much repeating a word helps, and how much the length of a passage matters.
const REPEAT: f32 = 0.9;
const LENGTH: f32 = 0.4;

/// Words that are in nearly every text.
const COMMON: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it", "no", "not", "of",
    "on", "or", "such", "that", "the", "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
];

#[derive(Default)]
pub struct WordIndex {
    lists: HashMap<String, Vec<(u32, u32)>>,
    lengths: Vec<u32>,
    total: u64,
}

pub fn terms(text: &str) -> impl Iterator<Item = String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .filter(|w| !COMMON.contains(&w.as_str()))
        .map(|w| stem(&w))
}

impl WordIndex {
    /// Adds the next passage. Passages are numbered in the order in which they arrive.
    pub fn add(&mut self, text: &str) {
        let passage = self.lengths.len() as u32;
        let mut length = 0;
        for term in terms(text) {
            length += 1;
            let list = self.lists.entry(term).or_default();
            match list.last_mut() {
                Some((last, times)) if *last == passage => *times += 1,
                _ => list.push((passage, 1)),
            }
        }
        self.lengths.push(length);
        self.total += length as u64;
    }

    /// The best passages with their points, best first.
    pub fn search(&self, question: &str, count: usize) -> Vec<(u32, f32)> {
        let passages = self.lengths.len() as f32;
        let average = self.total as f32 / passages;
        let mut points = vec![0f32; self.lengths.len()];
        for term in terms(question) {
            let Some(list) = self.lists.get(&term) else { continue };
            let found_in = list.len() as f32;
            let rarity = (1.0 + (passages - found_in + 0.5) / (found_in + 0.5)).ln();
            for &(passage, times) in list {
                let length = self.lengths[passage as usize] as f32 / average;
                let times = times as f32;
                points[passage as usize] += rarity * times / (times + REPEAT * (1.0 - LENGTH + LENGTH * length));
            }
        }
        let mut found: Vec<(u32, f32)> = (0..).zip(points).filter(|(_, p)| *p > 0.0).collect();
        let better = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if found.len() > count {
            found.select_nth_unstable_by(count, better);
            found.truncate(count);
        }
        found.sort_by(better);
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rare_words_and_short_passages_win() {
        let mut index = WordIndex::default();
        for text in ["the cat sat", "a dog and a cat and a bird and a fish", "dogs bark", "nothing here"] {
            index.add(text);
        }
        let order = |q: &str| index.search(q, 10).iter().map(|r| r.0).collect::<Vec<_>>();
        assert_eq!(order("cats"), [0, 1]);
        assert_eq!(order("barking dog"), [2, 1]);
        assert_eq!(order("the of and"), []);
        assert_eq!(index.search("cat dog bird", 1).len(), 1);
        assert!(WordIndex::default().search("cat", 3).is_empty());
    }
}
