//! Splits text into the word pieces that BERT knows: "unbelievable" becomes un, ##bel, ##ie, ##vable.

use crate::Result;
use std::collections::HashMap;
use std::sync::OnceLock;

pub struct WordPiece {
    pieces: HashMap<String, u32>,
    unknown: u32,
    start: u32,
    end: u32,
}

impl WordPiece {
    pub fn new(vocabulary: Vec<String>) -> Result<Self> {
        let pieces: HashMap<String, u32> = vocabulary.into_iter().zip(0..).collect();
        let find = |name: &str| pieces.get(name).copied().ok_or(format!("the vocabulary has no {name}"));
        Ok(WordPiece { unknown: find("[UNK]")?, start: find("[CLS]")?, end: find("[SEP]")?, pieces })
    }

    pub fn split(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        for word in words(text) {
            self.split_word(&word, &mut out);
        }
        out
    }

    /// Takes the longest known piece from the front, again and again.
    fn split_word(&self, word: &str, out: &mut Vec<u32>) {
        let before = out.len();
        let mut rest = word;
        let mut piece = String::new();
        while !rest.is_empty() && word.chars().count() <= 100 {
            let ends = rest.char_indices().map(|(i, c)| i + c.len_utf8()).rev();
            let found = ends.into_iter().find_map(|end| {
                piece.clear();
                if rest.len() < word.len() {
                    piece.push_str("##");
                }
                piece.push_str(&rest[..end]);
                self.pieces.get(&piece).map(|&id| (id, end))
            });
            let Some((id, end)) = found else { break };
            out.push(id);
            rest = &rest[end..];
        }
        if !rest.is_empty() {
            out.truncate(before);
            out.push(self.unknown);
        }
    }

    pub fn single(&self, text: &str, limit: usize) -> Vec<u32> {
        let mut pieces = self.split(text);
        pieces.truncate(limit - 2);
        [&[self.start], &pieces[..], &[self.end]].concat()
    }

    /// Two texts in one list, and where the second one begins. The longer one is cut if needed.
    pub fn pair(&self, first: &str, second: &str, limit: usize) -> (Vec<u32>, usize) {
        let (mut a, mut b) = (self.split(first), self.split(second));
        while a.len() + b.len() > limit - 3 {
            if a.len() > b.len() { a.pop() } else { b.pop() };
        }
        let start_of_second = a.len() + 2;
        ([&[self.start], &a[..], &[self.end], &b, &[self.end]].concat(), start_of_second)
    }
}

/// Small letters without accents, with every punctuation mark as a word of its own.
fn words(text: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    for c in text.chars().flat_map(char::to_lowercase) {
        if c == '\0' || c == '\u{FFFD}' || (c.is_control() && !c.is_whitespace()) || is_invisible(c) || is_accent(c) {
            continue;
        }
        if c.is_whitespace() {
            words.push(String::new());
        } else if is_punctuation(c) || is_chinese(c) {
            words.push(c.to_string());
            words.push(String::new());
        } else {
            words.last_mut().unwrap().push(without_accent(c));
        }
    }
    words.retain(|w| !w.is_empty());
    words
}

/// The standard library knows nothing about accents, so accents.txt lists them: the plain letter,
/// a space, and all letters that are made from it.
fn without_accent(c: char) -> char {
    static TABLE: OnceLock<HashMap<char, char>> = OnceLock::new();
    if c.is_ascii() {
        return c;
    }
    let table = TABLE.get_or_init(|| {
        let lines = include_str!("accents.txt").lines();
        lines.flat_map(|line| {
            let mut letters = line.chars();
            let plain = letters.next().unwrap();
            letters.skip(1).map(move |c| (c, plain))
        }).collect()
    });
    *table.get(&c).unwrap_or(&c)
}

fn is_accent(c: char) -> bool {
    matches!(c, '\u{300}'..='\u{36F}' | '\u{483}'..='\u{487}' | '\u{591}'..='\u{5BD}' | '\u{610}'..='\u{61A}'
        | '\u{64B}'..='\u{65F}' | '\u{1AB0}'..='\u{1ACE}' | '\u{1DC0}'..='\u{1DFF}' | '\u{20D0}'..='\u{20F0}' | '\u{FE00}'..='\u{FE0F}')
}

fn is_invisible(c: char) -> bool {
    matches!(c, '\u{AD}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}')
}

fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c, '¡' | '§' | '«' | '¶' | '·' | '»' | '¿' | '\u{37E}' | '\u{387}' | '\u{55A}'..='\u{55F}' | '\u{589}' | '\u{58A}'
            | '\u{5BE}' | '\u{5F3}' | '\u{5F4}' | '\u{60C}' | '\u{61B}' | '\u{61F}' | '\u{66A}'..='\u{66D}' | '\u{964}' | '\u{965}'
            | '\u{2010}'..='\u{2027}' | '\u{2030}'..='\u{2043}' | '\u{2045}'..='\u{2051}' | '\u{2053}'..='\u{205E}'
            | '\u{207D}' | '\u{207E}' | '\u{208D}' | '\u{208E}' | '\u{2308}'..='\u{230B}' | '\u{2329}' | '\u{232A}'
            | '\u{27E6}'..='\u{27EF}' | '\u{3001}'..='\u{3003}' | '\u{3008}'..='\u{3011}' | '\u{3014}'..='\u{301F}' | '\u{30FB}'
            | '\u{FF01}'..='\u{FF03}' | '\u{FF05}'..='\u{FF0A}' | '\u{FF0C}'..='\u{FF0F}' | '\u{FF1A}' | '\u{FF1B}' | '\u{FF1F}' | '\u{FF20}')
}

fn is_chinese(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{20000}'..='\u{2CEAF}' | '\u{F900}'..='\u{FAFF}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_like_bert() {
        let pieces = "[UNK] [CLS] [SEP] un ##believ ##able cafe ! s ' it";
        let w = WordPiece::new(pieces.split(' ').map(String::from).collect()).unwrap();
        assert_eq!(w.split("Unbelievable CAFÉ!"), [3, 4, 5, 6, 7]);
        assert_eq!(w.split("it's xyz"), [10, 9, 8, 0]);
        assert_eq!(w.pair("it", "cafe !", 6), (vec![1, 10, 2, 6, 7, 2], 3));
        assert_eq!(w.pair("it", "cafe ! ! ! !", 6).0.len(), 6);
        assert_eq!(w.single("", 8), [1, 2]);
    }
}
