//! Puts the parts together: a library of documents, the search in it, and the written answer.

use crate::bert::Bert;
use crate::bm25::WordIndex;
use crate::chunk::{self, Passage};
use crate::hnsw::{MeaningIndex, Seen, Step};
use crate::qwen::Qwen;
use crate::{Result, math, pool};
use std::ops::Range;

/// How many passages each of the two searches brings.
const FROM_EACH: usize = 50;
/// How many of them the slower and better re-ranking model reads.
const JUDGED: usize = 20;
/// How many passages the language model gets to read.
pub const USED: usize = 4;
/// The most tokens in an answer.
pub const LONGEST: usize = 120;
/// How many times the judge's list counts. Chosen with `checks/search.py tune` and `checks/answers.py tune`.
const JUDGE: f64 = 5.0;
const SEARCH_EFFORT: usize = 64;
const BUILD_EFFORT: usize = 200;

pub struct Document {
    pub name: String,
    pub text: String,
}

pub struct Library {
    pub documents: Vec<Document>,
    /// Every passage with the number of its document.
    pub passages: Vec<(u32, Passage)>,
    pub meanings: MeaningIndex,
    words: WordIndex,
    seen: Seen,
}

/// A passage that was found, and its place in each of the lists (0 is the first).
#[derive(Debug, Clone)]
pub struct Hit {
    pub passage: u32,
    pub by_words: Option<usize>,
    pub by_meaning: Option<usize>,
    pub judged: Option<f32>,
}

impl Library {
    pub fn new(width: usize) -> Self {
        Library {
            documents: vec![],
            passages: vec![],
            meanings: MeaningIndex::new(width, BUILD_EFFORT),
            words: WordIndex::default(),
            seen: Seen::default(),
        }
    }

    /// Adds a document. `progress` hears how many of its passages are done.
    pub fn add(&mut self, document: Document, embedder: &Bert, mut progress: impl FnMut(usize, usize)) {
        let passages = chunk::cut(&document.text);
        let number = self.documents.len() as u32;
        let first = self.passages.len();
        self.documents.push(document);
        self.passages.extend(passages.into_iter().map(|p| (number, p)));
        let all: Vec<usize> = (first..self.passages.len()).collect();
        let mut done = 0;
        for group in all.chunks(32) {
            let vectors = pool::map(group.len(), |i| embedder.embed(&self.with_title(group[i])));
            for (&passage, vector) in group.iter().zip(vectors) {
                self.add_to_indexes(passage, &vector);
            }
            done += group.len();
            progress(done, all.len());
        }
    }

    fn add_to_indexes(&mut self, passage: usize, vector: &[f32]) {
        self.meanings.add(vector, &mut self.seen);
        self.words.add(&self.with_title(passage));
    }

    /// How many passages the last search by meaning was compared with.
    pub fn compared(&self) -> usize {
        self.seen.compared
    }

    pub fn text(&self, passage: usize) -> &str {
        let (document, p) = &self.passages[passage];
        &self.documents[*document as usize].text[p.range.clone()]
    }

    pub fn title(&self, passage: usize) -> String {
        let (document, p) = &self.passages[passage];
        let name = &self.documents[*document as usize].name;
        if p.heading.is_empty() { name.clone() } else { format!("{name} > {}", p.heading) }
    }

    /// A passage alone often doesn't say what it is about, so the title is always read with it.
    fn with_title(&self, passage: usize) -> String {
        format!("{}\n{}", self.title(passage), self.text(passage))
    }

    /// Finds the passages that fit a question, the best first.
    pub fn search(
        &mut self,
        question: &str,
        embedder: &Bert,
        judge: Option<&Bert>,
        count: usize,
        steps: Option<&mut Vec<Step>>,
    ) -> Result<Vec<Hit>> {
        let goal = embedder.embed_question(question);
        let by_meaning = self.meanings.search(&goal, FROM_EACH, SEARCH_EFFORT, &mut self.seen, steps);
        let by_words = self.words.search(question, FROM_EACH);
        let mut hits = merge(&by_words, &by_meaning);
        if let Some(judge) = judge {
            hits.truncate(JUDGED.max(count));
            let scores = pool::map(hits.len(), |i| judge.judge(question, &self.with_title(hits[i].passage as usize)));
            for (hit, score) in hits.iter_mut().zip(scores) {
                hit.judged = Some(score?);
            }
            hits = with_judge(hits);
        }
        hits.truncate(count);
        Ok(hits)
    }

    /// The whole library as one file: the documents, and the vectors so that nothing has to be read again.
    pub fn save(&self) -> Vec<u8> {
        let mut out = b"FLINT001".to_vec();
        let number = |out: &mut Vec<u8>, n: usize| out.extend((n as u32).to_le_bytes());
        number(&mut out, self.meanings.width());
        number(&mut out, self.documents.len());
        for d in &self.documents {
            for text in [&d.name, &d.text] {
                number(&mut out, text.len());
                out.extend(text.bytes());
            }
        }
        // One byte per number is precise enough: the order of results stays nearly the same.
        for passage in 0..self.passages.len() as u32 {
            let vector = self.meanings.vector(passage);
            let largest = vector.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
            out.extend(vector.iter().map(|v| (v / largest * 127.0).round() as i8 as u8));
        }
        out
    }

    pub fn load(file: &[u8]) -> Result<Self> {
        let mut rest = file.strip_prefix(b"FLINT001").ok_or("this is not a Flint library")?;
        fn number(rest: &mut &[u8]) -> Result<usize> {
            let (head, tail) = rest.split_first_chunk().ok_or("the library file is cut off")?;
            *rest = tail;
            Ok(u32::from_le_bytes(*head) as usize)
        }
        fn text(rest: &mut &[u8]) -> Result<String> {
            let len = number(rest)?;
            let (head, tail) = rest.split_at_checked(len).ok_or("the library file is cut off")?;
            *rest = tail;
            String::from_utf8(head.to_vec()).map_err(|_| "the library file is damaged".into())
        }
        let width = number(&mut rest)?;
        if width == 0 || width > 1 << 16 {
            return Err("the library file is damaged".into());
        }
        let mut library = Library::new(width);
        for i in 0..number(&mut rest)? {
            let document = Document { name: text(&mut rest)?, text: text(&mut rest)? };
            library.passages.extend(chunk::cut(&document.text).into_iter().map(|p| (i as u32, p)));
            library.documents.push(document);
        }
        if rest.len() != library.passages.len() * width {
            return Err("the library file is damaged".into());
        }
        for (passage, bytes) in rest.chunks_exact(width).enumerate() {
            let mut vector: Vec<f32> = bytes.iter().map(|&b| b as i8 as f32).collect();
            math::normalize(&mut vector);
            library.add_to_indexes(passage, &vector);
        }
        Ok(library)
    }
}

/// Reciprocal rank fusion: only the places in both lists count, because the points of the two
/// searches can't be compared with each other.
fn merge(by_words: &[(u32, f32)], by_meaning: &[(u32, f32)]) -> Vec<Hit> {
    let mut hits: Vec<Hit> = vec![];
    for (place, (passage, _)) in by_words.iter().enumerate() {
        hits.push(Hit { passage: *passage, by_words: Some(place), by_meaning: None, judged: None });
    }
    for (place, (passage, _)) in by_meaning.iter().enumerate() {
        match hits.iter_mut().find(|h| h.passage == *passage) {
            Some(hit) => hit.by_meaning = Some(place),
            None => hits.push(Hit { passage: *passage, by_words: None, by_meaning: Some(place), judged: None }),
        }
    }
    hits.sort_by(|a, b| points(b).total_cmp(&points(a)).then(a.passage.cmp(&b.passage)));
    hits
}

/// The judge's order is a third list that counts more than the other two. If the judge decides alone,
/// questions about facts get slightly better, but scientific claims much worse.
fn with_judge(mut hits: Vec<Hit>) -> Vec<Hit> {
    hits.sort_by(|a, b| b.judged.unwrap_or(f32::MIN).total_cmp(&a.judged.unwrap_or(f32::MIN)));
    let mut rated: Vec<(f64, Hit)> = hits.into_iter().enumerate().map(|(place, h)| (points(&h) + JUDGE / (61 + place) as f64, h)).collect();
    rated.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.passage.cmp(&b.1.passage)));
    rated.into_iter().map(|r| r.1).collect()
}

fn points(hit: &Hit) -> f64 {
    [hit.by_words, hit.by_meaning].iter().flatten().map(|&place| 1.0 / (61 + place) as f64).sum()
}

/// A part of a passage that the model looked at, with a weight between 0 and 1.
#[derive(Debug, Clone)]
pub struct Glance {
    /// The place of the passage in the list that the model was given.
    pub source: usize,
    /// Bytes inside the text of that passage.
    pub range: Range<usize>,
    pub weight: f32,
}

/// Layers and heads of Qwen3 0.6B that look at the word the model is about to copy. Found with
/// `check heads` on training questions, see docs/how-it-works.md.
pub const COPY_HEADS: &[(usize, usize)] = &[(16, 14), (21, 8), (20, 14), (21, 9), (16, 15)];

/// The sentence the model is told to use when the passages don't have the answer.
pub const NOT_FOUND: &str = "I can't find this in the documents.";

/// A small model rarely admits that it doesn't know, but it shows some doubt. If it gives the first
/// word of `NOT_FOUND` at least this probability, Flint takes that for a no. Chosen on tuning questions.
const DOUBT: f32 = 0.03;

const TASK: &str = "Answer the question with the passages. Use only what they say. \
Answer with one short sentence. If the passages do not contain the answer, reply only: I can't find this in the documents.";

/// Without passages the model answers from memory. Only used to measure how much the search helps.
const TASK_ALONE: &str = "Answer the question with one short sentence.";

/// What the model gets to read, and which token came from which part of which passage.
pub struct Prompt {
    pub tokens: Vec<u32>,
    pub origins: Vec<Option<(usize, Range<usize>)>>,
}

pub fn prompt(model: &Qwen, question: &str, passages: &[(String, &str)]) -> Result<Prompt> {
    let mut prompt = Prompt { tokens: vec![], origins: vec![] };
    let say = |prompt: &mut Prompt, text: &str, source: Option<usize>| {
        let mut at = 0;
        for token in model.tokenizer.encode(text) {
            let end = at + model.tokenizer.bytes(token).len();
            prompt.tokens.push(token);
            prompt.origins.push(source.map(|s| (s, at..end)));
            at = end;
        }
    };
    let mark = |prompt: &mut Prompt, name: &str| -> Result<()> {
        prompt.tokens.push(model.tokenizer.special(name)?);
        prompt.origins.push(None);
        Ok(())
    };
    mark(&mut prompt, "<|im_start|>")?;
    let task = if passages.is_empty() { TASK_ALONE } else { TASK };
    say(&mut prompt, &format!("system\n{task}"), None);
    mark(&mut prompt, "<|im_end|>")?;
    say(&mut prompt, "\n", None);
    mark(&mut prompt, "<|im_start|>")?;
    say(&mut prompt, "user\n", None);
    for (i, (title, text)) in passages.iter().enumerate() {
        say(&mut prompt, &format!("Passage {} ({title}):\n", i + 1), None);
        say(&mut prompt, text, Some(i));
        say(&mut prompt, "\n\n", None);
    }
    say(&mut prompt, &format!("Question: {question}"), None);
    mark(&mut prompt, "<|im_end|>")?;
    say(&mut prompt, "\n", None);
    mark(&mut prompt, "<|im_start|>")?;
    // Qwen3 can think aloud before it answers. An empty thought makes it answer at once.
    say(&mut prompt, "assistant\n", None);
    mark(&mut prompt, "<think>")?;
    say(&mut prompt, "\n\n", None);
    mark(&mut prompt, "</think>")?;
    say(&mut prompt, "\n\n", None);
    Ok(prompt)
}

/// Writes the answer. `each` gets every piece of text as soon as it is there, with the parts of the
/// passages the model looked at for it. The model always takes the most likely word, so the same
/// question gives the same answer.
pub fn answer(
    model: &Qwen,
    prompt: &Prompt,
    longest: usize,
    mut reading: impl FnMut(usize, usize),
    mut each: impl FnMut(&[u8], Vec<Glance>),
) -> Result<()> {
    let end = [model.tokenizer.special("<|im_end|>")?, model.tokenizer.special("<|endoftext|>")?];
    let mut memory = model.memory();
    let mut looks = vec![];
    let mut scores = vec![];
    // Reading in parts makes it possible to show how far it is.
    let last = prompt.tokens.len().saturating_sub(1) / 64;
    for (i, part) in prompt.tokens.chunks(64).enumerate() {
        scores = model.read(part, &mut memory, (i == last).then_some(&mut looks));
        reading(memory.tokens, prompt.tokens.len());
    }
    let mut chances = scores.clone();
    math::softmax(&mut chances);
    let has_passages = prompt.origins.iter().any(Option::is_some);
    if has_passages && model.tokenizer.encode(NOT_FOUND).first().is_some_and(|&no| chances[no as usize] >= DOUBT) {
        each(NOT_FOUND.as_bytes(), vec![]);
        return Ok(());
    }
    for _ in 0..longest {
        let token = (0..).zip(&scores).max_by(|a, b| a.1.total_cmp(b.1)).ok_or("the prompt is empty")?.0;
        if end.contains(&token) {
            break;
        }
        each(model.tokenizer.bytes(token), glances(model, prompt, &looks));
        looks.clear();
        scores = model.read(&[token], &mut memory, Some(&mut looks));
    }
    Ok(())
}

/// Averages where the copying heads looked, and keeps what is in the passages.
fn glances(model: &Qwen, prompt: &Prompt, looks: &[Vec<f32>]) -> Vec<Glance> {
    let mut found = vec![];
    for (position, origin) in prompt.origins.iter().enumerate() {
        let Some((source, range)) = origin else { continue };
        let sum: f32 = COPY_HEADS.iter().map(|(layer, head)| looks[layer * model.heads + head][position]).sum();
        let weight = sum / COPY_HEADS.len().max(1) as f32;
        if weight > 0.02 {
            found.push(Glance { source: *source, range: range.clone(), weight });
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn being_in_both_lists_wins() {
        let hits = merge(&[(1, 9.0), (2, 8.0)], &[(3, 0.9), (2, 0.8)]);
        assert_eq!(hits.iter().map(|h| h.passage).collect::<Vec<_>>(), [2, 1, 3]);
        assert_eq!((hits[0].by_words, hits[0].by_meaning), (Some(1), Some(1)));
    }

    #[test]
    fn the_judge_can_change_the_order() {
        let mut hits = merge(&[(1, 9.0), (2, 8.0)], &[(1, 0.9), (2, 0.8), (3, 0.7)]);
        hits.iter_mut().for_each(|h| h.judged = Some(h.passage as f32));
        assert_eq!(with_judge(hits).iter().map(|h| h.passage).collect::<Vec<_>>(), [2, 1, 3]);
    }

    #[test]
    fn a_saved_library_comes_back() {
        let mut library = Library::new(4);
        library.documents.push(Document { name: "Cats".into(), text: "Cats sleep.\n\n# Food\nThey eat fish.".into() });
        library.passages = chunk::cut(&library.documents[0].text).into_iter().map(|p| (0, p)).collect();
        library.add_to_indexes(0, &[1.0, 0.0, 0.0, 0.0]);
        library.add_to_indexes(1, &[0.0, 0.6, 0.8, 0.0]);
        let saved = library.save();
        let loaded = Library::load(&saved).unwrap();
        assert_eq!(loaded.title(1), "Cats > Food");
        assert_eq!(loaded.text(1), "They eat fish.");
        assert!((loaded.meanings.vector(1)[2] - 0.8).abs() < 0.01);
        assert_eq!(loaded.words.search("fish", 5)[0].0, 1);
        for end in 0..saved.len() {
            assert!(Library::load(&saved[..end]).is_err());
        }
    }
}
