//! Qwen3, the language model that writes the answer.
//!
//! It reads a list of tokens and gives every token of its vocabulary a score for coming next.

use crate::bpe::Bpe;
use crate::gguf::{Gguf, Source};
use crate::math::{exp, rms_norm, softmax};
use crate::pool::{self, Slots};
use crate::simd::{add_scaled, dot, mix};
use crate::tensor::Matrix;
use crate::Result;

struct Layer {
    input_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    joined: Matrix,
    middle_norm: Vec<f32>,
    gate: Matrix,
    wide: Matrix,
    narrow: Matrix,
}

pub struct Qwen {
    pub tokenizer: Bpe,
    pub heads: usize,
    /// Groups of heads share keys and values to save memory. This is the number of groups.
    groups: usize,
    head_size: usize,
    width: usize,
    turn_base: f64,
    eps: f32,
    words: Matrix,
    /// Small models use the word table a second time to score the next word, larger ones have their own.
    scores: Option<Matrix>,
    layers: Vec<Layer>,
    last_norm: Vec<f32>,
}

/// What the model remembers of the text so far: keys and values, for every layer and group.
pub struct Memory {
    pub tokens: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl Qwen {
    pub fn load<S: Source>(source: S) -> Result<Self> {
        let file = &mut Gguf::open(source)?;
        if file.text("general.architecture") != Ok("qwen3") {
            return Err("this is not a Qwen3 model".into());
        }
        let tokens = file.take_texts("tokenizer.ggml.tokens")?;
        let tokenizer = Bpe::new(tokens, file.take_texts("tokenizer.ggml.merges")?)?;
        let mut layers = vec![];
        for i in 0..file.number("qwen3.block_count")? as usize {
            let name = |part: &str| format!("blk.{i}.{part}.weight");
            layers.push(Layer {
                input_norm: file.floats(&name("attn_norm"))?,
                query: file.matrix(&name("attn_q"))?,
                key: file.matrix(&name("attn_k"))?,
                value: file.matrix(&name("attn_v"))?,
                query_norm: file.floats(&name("attn_q_norm"))?,
                key_norm: file.floats(&name("attn_k_norm"))?,
                joined: file.matrix(&name("attn_output"))?,
                middle_norm: file.floats(&name("ffn_norm"))?,
                gate: file.matrix(&name("ffn_gate"))?,
                wide: file.matrix(&name("ffn_up"))?,
                narrow: file.matrix(&name("ffn_down"))?,
            });
        }
        let words = file.matrix("token_embd.weight")?;
        // Files of the smallest model may hold the word table twice. The copy is not needed.
        let scores = if words.cols > 1024 && file.has("output.weight") { Some(file.matrix("output.weight")?) } else { None };
        Ok(Qwen {
            tokenizer,
            heads: file.number("qwen3.attention.head_count")? as usize,
            groups: file.number("qwen3.attention.head_count_kv")? as usize,
            head_size: file.number("qwen3.attention.key_length")? as usize,
            width: words.cols,
            turn_base: file.number("qwen3.rope.freq_base")?,
            eps: file.number("qwen3.attention.layer_norm_rms_epsilon")? as f32,
            words,
            scores,
            layers,
            last_norm: file.floats("output_norm.weight")?,
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    pub fn memory(&self) -> Memory {
        let empty = vec![vec![]; self.layers.len() * self.groups];
        Memory { tokens: 0, keys: empty.clone(), values: empty }
    }

    /// Reads more tokens and returns the scores for the token that follows the last one.
    ///
    /// `looks`, if given, receives where the last token looked: for every layer and head one
    /// number per token so far.
    pub fn read(&self, tokens: &[u32], memory: &mut Memory, mut looks: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let mut x = vec![0f32; tokens.len() * self.width];
        for (row, &token) in x.chunks_exact_mut(self.width).zip(tokens) {
            self.words.row_as_floats(token as usize, row);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let input = self.normed(&x, &layer.input_norm);
            let change = self.attention(i, &input, memory, looks.as_deref_mut());
            add_scaled(&mut x, &change, 1.0);

            let input = self.normed(&x, &layer.middle_norm);
            let mut wide = layer.wide.apply(&input, None);
            for (w, g) in wide.iter_mut().zip(layer.gate.apply(&input, None)) {
                *w *= g / (1.0 + exp(-g));
            }
            add_scaled(&mut x, &layer.narrow.apply(&wide, None), 1.0);
        }
        memory.tokens += tokens.len();
        let last = self.normed(&x[x.len() - self.width..], &self.last_norm);
        self.scores.as_ref().unwrap_or(&self.words).apply(&last, None)
    }

    fn normed(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        out.chunks_exact_mut(self.width).for_each(|row| rms_norm(row, weight, self.eps));
        out
    }

    /// Every token looks at itself and the tokens before it, and takes over a mix of what they carry.
    fn attention(&self, index: usize, x: &[f32], memory: &mut Memory, looks: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let layer = &self.layers[index];
        let (size, before) = (self.head_size, memory.tokens);
        let count = x.len() / self.width;
        let mut query = layer.query.apply(x, None);
        let mut key = layer.key.apply(x, None);
        let value = layer.value.apply(x, None);
        let turns: Vec<_> = (before..before + count).map(|position| self.turn(position)).collect();
        for (list, norm, heads) in [(&mut query, &layer.query_norm, self.heads), (&mut key, &layer.key_norm, self.groups)] {
            for (i, part) in list.chunks_exact_mut(size).enumerate() {
                rms_norm(part, norm, self.eps);
                turn_by(part, &turns[i / heads]);
            }
        }
        // Keep the numbers of one group next to each other, they are always read together.
        for group in 0..self.groups {
            let slot = index * self.groups + group;
            for i in 0..count {
                let part = (i * self.groups + group) * size..(i * self.groups + group + 1) * size;
                memory.keys[slot].extend(&key[part.clone()]);
                memory.values[slot].extend(&value[part]);
            }
        }

        let mut mixed = vec![0f32; count * self.heads * size];
        let slots = Slots::new(&mut mixed);
        let mut last_looks = vec![vec![]; if looks.is_some() { self.heads } else { 0 }];
        let look_slots = Slots::new(&mut last_looks);
        const TASK: usize = 16;
        let parts = count.div_ceil(TASK);
        let shrink = 1.0 / (size as f32).sqrt();
        pool::run(self.heads * parts, |task| {
            let (head, part) = (task / parts, task % parts);
            let slot = index * self.groups + head * self.groups / self.heads;
            let (keys, values) = (&memory.keys[slot], &memory.values[slot]);
            for i in part * TASK..((part + 1) * TASK).min(count) {
                let q = &query[(i * self.heads + head) * size..][..size];
                let mut weights: Vec<f32> = keys.chunks_exact(size).take(before + i + 1).map(|k| dot(q, k) * shrink).collect();
                softmax(&mut weights);
                // Every head of every token has its own place in the result.
                let out = unsafe { slots.part((i * self.heads + head) * size, size) };
                mix(&weights, &values[..weights.len() * size], out);
                if i == count - 1 && look_slots.len() > 0 {
                    unsafe { look_slots.part(head, 1)[0] = weights };
                }
            }
        });
        if let Some(looks) = looks {
            looks.extend(last_looks);
        }
        layer.joined.apply(&mixed, None)
    }

    /// Positions are marked by turning pairs of numbers like clock hands, each pair at its own speed.
    fn turn(&self, position: usize) -> Vec<(f32, f32)> {
        let half = self.head_size / 2;
        (0..half).map(|i| {
            let angle = position as f64 / self.turn_base.powf(i as f64 / half as f64);
            (angle.cos() as f32, angle.sin() as f32)
        }).collect()
    }
}

fn turn_by(row: &mut [f32], turn: &[(f32, f32)]) {
    let (left, right) = row.split_at_mut(turn.len());
    for ((a, b), (cos, sin)) in left.iter_mut().zip(right).zip(turn) {
        (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
    }
}
