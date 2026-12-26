//! Splits text into the tokens of the language model, and joins them again.
//!
//! The text is cut into words first. Inside a word, the two neighbours that were seen together most
//! often during training are joined, then the next two, until no known pair is left.

use crate::Result;
use std::collections::HashMap;

pub struct Bpe {
    /// The bytes that each token stands for.
    bytes: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
    /// For a pair of tokens: how early to join it, and what comes out.
    joins: HashMap<(u32, u32), (u32, u32)>,
}

impl Bpe {
    pub fn new(tokens: Vec<String>, merges: Vec<String>) -> Result<Self> {
        let byte_of = readable_bytes();
        let to_bytes = |text: &str| -> Vec<u8> {
            // Special tokens contain characters outside the table and are kept as they are.
            text.chars().map(|c| byte_of.get(&c).copied()).collect::<Option<_>>().unwrap_or_else(|| text.bytes().collect())
        };
        let bytes: Vec<Vec<u8>> = tokens.iter().map(|t| to_bytes(t)).collect();
        let ids: HashMap<Vec<u8>, u32> = bytes.iter().cloned().zip(0..).collect();
        let mut joins = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let (left, right) = merge.split_once(' ').ok_or("a broken line in the merge list")?;
            let (left, right) = (to_bytes(left), to_bytes(right));
            let find = |b: &[u8]| ids.get(b).copied().ok_or("the merge list does not fit the vocabulary");
            joins.insert((find(&left)?, find(&right)?), (rank as u32, find(&[left, right].concat())?));
        }
        Ok(Bpe { bytes, ids, joins })
    }

    /// A token by its exact name, for marks such as `<|im_end|>`. `encode` never produces these, so
    /// a document cannot pretend to be an instruction.
    pub fn special(&self, name: &str) -> Result<u32> {
        self.ids.get(name.as_bytes()).copied().ok_or(format!("the model does not know {name}"))
    }

    pub fn bytes(&self, token: u32) -> &[u8] {
        &self.bytes[token as usize]
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        for word in words(text) {
            let mut parts: Vec<u32> = word.bytes().map(|b| self.ids[&vec![b]]).collect();
            loop {
                let pairs = parts.windows(2).enumerate();
                let best = pairs.filter_map(|(i, p)| self.joins.get(&(p[0], p[1])).map(|&(rank, id)| (rank, i, id))).min();
                let Some((_, i, id)) = best else { break };
                parts[i] = id;
                parts.remove(i + 1);
            }
            out.extend(parts);
        }
        out
    }
}

/// Vocabulary files write every byte as a visible character. This is the way back.
fn readable_bytes() -> HashMap<char, u8> {
    let visible = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut replaced = 256..;
    (0..=255u8).map(|b| {
        let code = if visible(b) { b as u32 } else { replaced.next().unwrap() };
        (char::from_u32(code).unwrap(), b)
    }).collect()
}

/// Cuts text where the model's authors cut it. Their rule is this regular expression, tried from
/// left to right:
/// `'s|'t|'re|'ve|'m|'ll|'d` or `[^\r\n\p{L}\p{N}]?\p{L}+` or `\p{N}` or
/// ` ?[^\s\p{L}\p{N}]+[\r\n]*` or `\s*[\r\n]+` or `\s+(?!\S)` or `\s+`
fn words(text: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut rest = text;
    while !rest.is_empty() {
        let (word, after) = rest.split_at(word_len(rest));
        out.push(word);
        rest = after;
    }
    out
}

fn word_len(text: &str) -> usize {
    let letter = |c: char| c.is_alphabetic();
    let line_end = |c: char| c == '\r' || c == '\n';
    let symbol = |c: char| !c.is_whitespace() && !c.is_alphanumeric();
    // How far a run of matching characters goes, starting at byte `from`.
    let run = |from: usize, test: &dyn Fn(char) -> bool| {
        text[from..].find(|c| !test(c)).map_or(text.len(), |n| from + n)
    };
    let first = text.chars().next().unwrap();
    let second_at = first.len_utf8();
    let second = text[second_at..].chars().next();

    if first == '\'' {
        for ending in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if text.get(1..1 + ending.len()).is_some_and(|t| t.eq_ignore_ascii_case(ending)) {
                return 1 + ending.len();
            }
        }
    }
    if letter(first) {
        return run(0, &letter);
    }
    if !line_end(first) && !first.is_numeric() && second.is_some_and(letter) {
        return run(second_at, &letter);
    }
    if first.is_numeric() {
        return second_at;
    }
    if symbol(first) || (first == ' ' && second.is_some_and(symbol)) {
        return run(run(second_at, &symbol), &line_end);
    }
    // Only white space is left. It ends after the last line break, or before the space that
    // belongs to the next word.
    let space_end = run(0, &char::is_whitespace);
    let spaces = &text[..space_end];
    if let Some(last) = spaces.rfind(line_end) {
        return last + 1;
    }
    let last_at = spaces.char_indices().last().unwrap().0;
    if space_end == text.len() || last_at == 0 { space_end } else { last_at }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_text_like_the_regular_expression() {
        let cut = words("It's 2026,  he'll  say\n\n \"hi!\"\n  x ");
        let right = ["It", "'s", " ", "2", "0", "2", "6", ",", " ", " he", "'ll", " ", " say", "\n\n", " \"", "hi", "!\"\n", " ", " x", " "];
        assert_eq!(cut, right);
    }

    #[test]
    fn joins_the_most_common_pair_first() {
        let mut tokens: Vec<String> = readable_bytes().into_keys().map(String::from).collect();
        tokens.sort();
        tokens.extend(["ab", "bc", "abc", "Ġa"].map(String::from));
        let bpe = Bpe::new(tokens, ["b c", "a bc", "a b", "Ġ a"].map(String::from).to_vec()).unwrap();
        let split = |t: &str| bpe.encode(t).iter().map(|&t| bpe.bytes(t).to_vec()).collect::<Vec<_>>();
        assert_eq!(split("abc"), [b"abc"]);
        assert_eq!(split("ab"), [b"ab"]);
        assert_eq!(split(" a🦊").concat(), " a🦊".as_bytes());
    }
}
