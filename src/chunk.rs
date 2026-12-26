//! Cuts documents into passages.
//!
//! A passage should be short enough to be about one thing and long enough to make sense alone. So
//! paragraphs are put together until a limit is reached, and only a paragraph that is too long is
//! cut, at the end of a sentence. Every passage remembers the headings above it.

use std::ops::Range;

/// Most words in one passage. The embedding model reads at most 512 tokens, about 350 words.
pub const MAX_WORDS: usize = 180;

#[derive(Debug, Clone, PartialEq)]
pub struct Passage {
    /// Where it stands in the document, in bytes.
    pub range: Range<usize>,
    /// The headings above it, from the outside to the inside.
    pub heading: String,
}

pub fn cut(text: &str) -> Vec<Passage> {
    let mut passages: Vec<Passage> = vec![];
    let mut headings: Vec<(usize, &str)> = vec![];
    let mut heading = String::new();
    let mut words_so_far = 0;
    for block in paragraphs(text) {
        if let Some((level, title)) = as_heading(&text[block.clone()]) {
            headings.retain(|(l, _)| *l < level);
            headings.push((level, title));
            heading = headings.iter().map(|h| h.1).collect::<Vec<_>>().join(" > ");
            words_so_far = usize::MAX;
            continue;
        }
        for piece in sentences_up_to(text, block, MAX_WORDS) {
            let words = text[piece.clone()].split_whitespace().count();
            match passages.last_mut() {
                Some(last) if words_so_far.saturating_add(words) <= MAX_WORDS => last.range.end = piece.end,
                _ => {
                    passages.push(Passage { range: piece, heading: heading.clone() });
                    words_so_far = 0;
                }
            }
            words_so_far += words;
        }
    }
    passages
}

/// Parts of the text with an empty line between them. A heading is always a part of its own.
fn paragraphs(text: &str) -> Vec<Range<usize>> {
    let mut parts = vec![];
    let mut open: Option<Range<usize>> = None;
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let inner = at + (line.len() - line.trim_start().len())..at + line.trim_end().len();
        at += line.len();
        if line.trim().is_empty() {
            parts.extend(open.take());
        } else if as_heading(line.trim()).is_some() {
            parts.extend(open.take());
            parts.push(inner);
        } else {
            open = Some(open.map_or(inner.start, |o| o.start)..inner.end);
        }
    }
    parts.extend(open);
    parts
}

fn as_heading(line: &str) -> Option<(usize, &str)> {
    let title = line.trim_start_matches('#');
    let level = line.len() - title.len();
    ((1..=6).contains(&level) && title.starts_with(' ') && !line.contains('\n')).then(|| (level, title.trim()))
}

/// Cuts one paragraph after sentences, so that no piece has more than `most` words. A sentence that
/// is longer than that is cut between words.
fn sentences_up_to(text: &str, block: Range<usize>, most: usize) -> Vec<Range<usize>> {
    let mut pieces = vec![];
    let mut start = block.start;
    // The end of the last whole sentence, and the words up to there.
    let mut sentence_end = None;
    let mut words = 0;
    let mut end = block.start;
    for word in text[block.clone()].split_whitespace() {
        let word_start = word.as_ptr() as usize - text.as_ptr() as usize;
        if words == most {
            let (cut, kept) = sentence_end.take().unwrap_or((end, words));
            pieces.push(start..cut);
            let rest = &text[cut..];
            start = cut + (rest.len() - rest.trim_start().len());
            words -= kept;
        }
        words += 1;
        end = word_start + word.len();
        if word.trim_end_matches(['"', '\'', ')', ']', '”', '’']).ends_with(['.', '!', '?', '।']) {
            sentence_end = Some((end, words));
        }
    }
    if start < end {
        pieces.push(start..end);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_paragraphs_stay_together_and_headings_separate() {
        let text = "Intro one.\n\nIntro two.\n\n# Cats\nCats sleep.\n\n## Food\nThey eat.\n# Dogs\nDogs bark.\n";
        let cut = cut(text);
        let shown: Vec<_> = cut.iter().map(|p| (p.heading.as_str(), &text[p.range.clone()])).collect();
        let right = [("", "Intro one.\n\nIntro two."), ("Cats", "Cats sleep."), ("Cats > Food", "They eat."), ("Dogs", "Dogs bark.")];
        assert_eq!(shown, right);
    }

    #[test]
    fn no_word_is_lost_or_doubled() {
        let mut random = crate::math::Random::new(9);
        for _ in 0..200 {
            let mut text = String::new();
            for i in 0..random.next() % 900 {
                let ends = ["  ", ". ", "\n", "\n\n", "é ", " ", " ", " ", " "];
                text += &format!("w{i}{}", ends[random.next() as usize % ends.len()]);
            }
            let passages = cut(&text);
            let words: Vec<&str> = passages.iter().flat_map(|p| text[p.range.clone()].split_whitespace()).collect();
            assert_eq!(words, text.split_whitespace().collect::<Vec<_>>());
            assert!(passages.iter().all(|p| text[p.range.clone()].split_whitespace().count() <= MAX_WORDS));
        }
    }

    #[test]
    fn long_paragraphs_are_cut_after_a_sentence() {
        let text = "One two three four five. ".repeat(100);
        let passages = cut(&text);
        assert_eq!(passages.len(), 3);
        assert!(passages.iter().all(|p| text[p.range.clone()].ends_with("five.")));
    }
}
