//! BERT, a network that reads a text and turns it into numbers.
//!
//! It is used twice. One model turns a text into 384 numbers so that texts with a similar meaning
//! get similar numbers. Another one reads a question and a passage together and says how well they fit.

use crate::gguf::{Gguf, Source};
use crate::math::{gelu, layer_norm, normalize, softmax};
use crate::simd::{add_scaled, mix};
use crate::tensor::Matrix;
use crate::wordpiece::WordPiece;
use crate::Result;

/// The models have learned only this many positions.
pub const MAX_TOKENS: usize = 512;

/// The embedding model was trained with this sentence in front of questions, but not of passages.
const QUESTION_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

struct Dense {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Dense {
    fn load<S: Source>(file: &mut Gguf<S>, name: &str) -> Result<Self> {
        Ok(Dense { weight: file.matrix(&format!("{name}.weight"))?, bias: file.floats(&format!("{name}.bias"))? })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.weight.apply(x, Some(&self.bias))
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl Norm {
    fn load<S: Source>(file: &mut Gguf<S>, name: &str) -> Result<Self> {
        let eps = file.number("bert.eps")? as f32;
        Ok(Norm { weight: file.floats(&format!("{name}.weight"))?, bias: file.floats(&format!("{name}.bias"))?, eps })
    }

    /// Adds the change to every row and brings the row back to a normal size.
    fn add(&self, x: &mut [f32], change: &[f32]) {
        let width = self.weight.len();
        for (row, change) in x.chunks_exact_mut(width).zip(change.chunks_exact(width)) {
            add_scaled(row, change, 1.0);
            layer_norm(row, &self.weight, &self.bias, self.eps);
        }
    }
}

struct Layer {
    query: Dense,
    key: Dense,
    value: Dense,
    joined: Dense,
    joined_norm: Norm,
    wide: Dense,
    narrow: Dense,
    narrow_norm: Norm,
}

pub struct Bert {
    pub tokenizer: WordPiece,
    pub width: usize,
    heads: usize,
    words: Matrix,
    positions: Matrix,
    parts: Matrix,
    input_norm: Norm,
    layers: Vec<Layer>,
    /// Only the re-ranking model has these two.
    judge: Option<(Dense, Dense)>,
}

impl Bert {
    pub fn load<S: Source>(source: S) -> Result<Self> {
        let file = &mut Gguf::open(source)?;
        if file.text("general.architecture") != Ok("bert") {
            return Err("this is not a BERT model".into());
        }
        let mut layers = vec![];
        for i in 0..file.number("bert.layers")? as usize {
            let name = |part: &str| format!("encoder.layer.{i}.{part}");
            layers.push(Layer {
                query: Dense::load(file, &name("attention.self.query"))?,
                key: Dense::load(file, &name("attention.self.key"))?,
                value: Dense::load(file, &name("attention.self.value"))?,
                joined: Dense::load(file, &name("attention.output.dense"))?,
                joined_norm: Norm::load(file, &name("attention.output.LayerNorm"))?,
                wide: Dense::load(file, &name("intermediate.dense"))?,
                narrow: Dense::load(file, &name("output.dense"))?,
                narrow_norm: Norm::load(file, &name("output.LayerNorm"))?,
            });
        }
        let judge = if file.has("classifier.weight") {
            Some((Dense::load(file, "pooler.dense")?, Dense::load(file, "classifier")?))
        } else {
            None
        };
        let words = file.matrix("embeddings.word_embeddings.weight")?;
        Ok(Bert {
            tokenizer: WordPiece::new(file.take_texts("tokens")?)?,
            width: words.cols,
            heads: file.number("bert.heads")? as usize,
            words,
            positions: file.matrix("embeddings.position_embeddings.weight")?,
            parts: file.matrix("embeddings.token_type_embeddings.weight")?,
            input_norm: Norm::load(file, "embeddings.LayerNorm")?,
            layers,
            judge,
        })
    }

    /// The meaning of a passage as a vector of length 1.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let tokens = self.tokenizer.single(text, MAX_TOKENS);
        let mut meaning = self.read(&tokens, tokens.len());
        meaning.truncate(self.width);
        normalize(&mut meaning);
        meaning
    }

    pub fn embed_question(&self, text: &str) -> Vec<f32> {
        self.embed(&format!("{QUESTION_PREFIX}{text}"))
    }

    /// How well a passage answers a question. Higher is better, around zero is undecided.
    pub fn judge(&self, question: &str, passage: &str) -> Result<f32> {
        let (pool, score) = self.judge.as_ref().ok_or("this model cannot compare texts")?;
        let (tokens, first_part) = self.tokenizer.pair(question, passage, MAX_TOKENS);
        let hidden = self.read(&tokens, first_part);
        let mut summary = pool.apply(&hidden[..self.width]);
        summary.iter_mut().for_each(|v| *v = v.tanh());
        Ok(score.apply(&summary)[0])
    }

    /// Runs the network. The result has `width` numbers for every token.
    fn read(&self, tokens: &[u32], first_part: usize) -> Vec<f32> {
        let mut x = vec![0f32; tokens.len() * self.width];
        let mut look_up = vec![0f32; self.width];
        for (i, row) in x.chunks_exact_mut(self.width).enumerate() {
            let part = (i >= first_part) as usize;
            for (table, index) in [(&self.words, tokens[i] as usize), (&self.positions, i), (&self.parts, part)] {
                table.row_as_floats(index, &mut look_up);
                add_scaled(row, &look_up, 1.0);
            }
        }
        self.input_norm.add(&mut x, &vec![0.0; tokens.len() * self.width]);
        for layer in &self.layers {
            let seen = self.attention(layer, &x);
            layer.joined_norm.add(&mut x, &layer.joined.apply(&seen));
            let mut wide = layer.wide.apply(&x);
            gelu(&mut wide);
            layer.narrow_norm.add(&mut x, &layer.narrow.apply(&wide));
        }
        x
    }

    /// Every token looks at all tokens and takes over a mix of what they carry.
    fn attention(&self, layer: &Layer, x: &[f32]) -> Vec<f32> {
        let (query, key, value) = (layer.query.apply(x), layer.key.apply(x), layer.value.apply(x));
        let count = x.len() / self.width;
        let size = self.width / self.heads;
        let shrink = 1.0 / (size as f32).sqrt();
        let mut out = vec![0f32; x.len()];
        let mut weights = vec![0f32; count];
        // The numbers of one head, side by side. Keys are turned around: first number 0 of every
        // token, then number 1, so that one question is compared with all tokens at once.
        let (mut keys, mut values) = (vec![0f32; count * size], vec![0f32; count * size]);
        for head in 0..self.heads {
            let part = |i: usize| i * self.width + head * size..i * self.width + (head + 1) * size;
            for i in 0..count {
                values[i * size..][..size].copy_from_slice(&value[part(i)]);
                key[part(i)].iter().enumerate().for_each(|(d, k)| keys[d * count + i] = *k);
            }
            for i in 0..count {
                weights.fill(0.0);
                mix(&query[part(i)], &keys, &mut weights);
                weights.iter_mut().for_each(|w| *w *= shrink);
                softmax(&mut weights);
                mix(&weights, &values, &mut out[part(i)]);
            }
        }
        out
    }
}
