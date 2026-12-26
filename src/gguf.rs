//! Reads and writes GGUF, the file format in which language models are shared.
//!
//! A file has a header with settings, a list of tensors, and then the numbers. They are read one
//! tensor at a time, so that a browser never needs memory for the file and the model at once.

use crate::Result;
use crate::simd::BLOCK;
use crate::tensor::Matrix;
use std::collections::HashMap;

const F32: u32 = 0;
const F16: u32 = 1;
const Q4: u32 = 2;
/// Like `Q4`, but every block also has a number that is added.
const Q4_PLUS: u32 = 3;
const Q8: u32 = 8;
/// 6 bits, with one scale for 256 numbers and a rough second one for every 16 of them.
const Q6: u32 = 14;

pub trait Source {
    fn size(&self) -> u64;

    /// Fills `out` with the bytes that begin at `start`.
    fn read(&mut self, start: u64, out: &mut [u8]) -> Result<()>;
}

impl Source for std::fs::File {
    fn size(&self) -> u64 {
        self.metadata().map_or(0, |m| m.len())
    }

    fn read(&mut self, start: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        self.seek(SeekFrom::Start(start)).and_then(|_| self.read_exact(out)).map_err(|e| e.to_string())
    }
}

impl Source for &[u8] {
    fn size(&self) -> u64 {
        self.len() as u64
    }

    fn read(&mut self, start: u64, out: &mut [u8]) -> Result<()> {
        let from = self.get(start as usize..).and_then(|b| b.get(..out.len())).ok_or("the model file is cut off")?;
        out.copy_from_slice(from);
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    Number(f64),
    Text(String),
    Texts(Vec<String>),
    Skipped,
}

struct Tensor {
    /// The first number is the length of a row.
    shape: Vec<usize>,
    kind: u32,
    start: u64,
}

pub struct Gguf<S> {
    source: S,
    pub settings: HashMap<String, Value>,
    tensors: HashMap<String, Tensor>,
}

impl<S: Source> Gguf<S> {
    pub fn open(source: S) -> Result<Self> {
        let mut r = Reader { source, at: 0, buffer: vec![], buffer_start: 0 };
        if r.bytes(4)? != b"GGUF" {
            return Err("this is not a GGUF file".into());
        }
        let version = r.u32()?;
        if version != 3 && version != 2 {
            return Err(format!("GGUF version {version} is not supported"));
        }
        let (tensor_count, setting_count) = (r.u64()?, r.u64()?);
        let mut settings = HashMap::new();
        for _ in 0..setting_count {
            let key = r.text()?;
            let kind = r.u32()?;
            settings.insert(key, r.value(kind)?);
        }
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = r.text()?;
            let dimensions = r.u32()?;
            let shape = (0..dimensions).map(|_| r.u64().map(|n| n as usize)).collect::<Result<_>>()?;
            tensors.insert(name, Tensor { shape, kind: r.u32()?, start: r.u64()? });
        }
        let step = match settings.get("general.alignment") {
            Some(Value::Number(n)) => *n as u64,
            _ => 32,
        };
        let data = r.at.checked_next_multiple_of(step.max(1)).ok_or("the model file is damaged")?;
        tensors.values_mut().for_each(|t| t.start = t.start.saturating_add(data));
        Ok(Gguf { source: r.source, settings, tensors })
    }

    pub fn number(&self, key: &str) -> Result<f64> {
        match self.settings.get(key) {
            Some(Value::Number(n)) => Ok(*n),
            _ => Err(format!("the model file has no number called {key}")),
        }
    }

    pub fn text(&self, key: &str) -> Result<&str> {
        match self.settings.get(key) {
            Some(Value::Text(t)) => Ok(t),
            _ => Err(format!("the model file has no text called {key}")),
        }
    }

    pub fn take_texts(&mut self, key: &str) -> Result<Vec<String>> {
        match self.settings.remove(key) {
            Some(Value::Texts(t)) => Ok(t),
            _ => Err(format!("the model file has no list called {key}")),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn raw(&mut self, name: &str) -> Result<(usize, usize, u32, Vec<u8>)> {
        let t = self.tensors.get(name).ok_or(format!("the model file has no tensor called {name}"))?;
        let cols = t.shape.first().copied().unwrap_or(1);
        let rows = t.shape.iter().skip(1).try_fold(1usize, |all, n| all.checked_mul(*n)).unwrap_or(usize::MAX);
        if cols > 1 << 28 {
            return Err(format!("{name}: the model file is damaged"));
        }
        let row_bytes = match t.kind {
            F32 => cols * 4,
            F16 => cols * 2,
            Q4 if cols % BLOCK == 0 => cols / BLOCK * 18,
            Q4_PLUS if cols % BLOCK == 0 => cols / BLOCK * 20,
            Q6 if cols % 256 == 0 => cols / 256 * 210,
            Q8 if cols % BLOCK == 0 => cols / BLOCK * 34,
            kind => return Err(format!("{name}: number format {kind} is not supported")),
        };
        // Checked before asking for memory: a damaged file may claim any size.
        let size = rows.checked_mul(row_bytes).filter(|&n| t.start.saturating_add(n as u64) <= self.source.size());
        let mut bytes = vec![0; size.ok_or(format!("{name}: the model file is cut off or damaged"))?];
        self.source.read(t.start, &mut bytes)?;
        Ok((rows, cols, t.kind, bytes))
    }

    /// A list of ordinary numbers, such as a bias.
    pub fn floats(&mut self, name: &str) -> Result<Vec<f32>> {
        match self.raw(name)? {
            (_, _, F32, bytes) => Ok(bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
            (_, _, F16, bytes) => Ok(bytes.as_chunks().0.iter().map(|b| from_half(u16::from_le_bytes(*b))).collect()),
            _ => Err(format!("{name} is compressed")),
        }
    }

    /// A matrix with 8-bit weights. Weights with 4 bits are unpacked.
    pub fn matrix(&mut self, name: &str) -> Result<Matrix> {
        let (rows, cols, kind, bytes) = self.raw(name)?;
        if kind == F32 || kind == F16 {
            drop(bytes);
            return Ok(Matrix::from_floats(rows, cols, &self.floats(name)?));
        }
        let mut matrix = Matrix::zeros(rows, cols);
        if kind == Q6 {
            for (i, group) in bytes.as_chunks::<210>().0.iter().enumerate() {
                let values = unpack_six(group);
                for (b, block) in values.as_chunks::<BLOCK>().0.iter().enumerate() {
                    matrix.set_block_of_floats(i / (cols / 256), i % (cols / 256) * 8 + b, block);
                }
            }
            return Ok(matrix);
        }
        let block_bytes = match kind { Q4 => 18, Q4_PLUS => 20, _ => 34 };
        for (r, row) in bytes.chunks_exact(cols / BLOCK * block_bytes).enumerate() {
            for (b, block) in row.chunks_exact(block_bytes).enumerate() {
                let mut out = [0; BLOCK];
                let half = |at: usize| from_half(u16::from_le_bytes([block[at], block[at + 1]]));
                if kind == Q4_PLUS {
                    let (scale, plus) = (half(0), half(2));
                    let values = std::array::from_fn(|i| (block[4 + i % 16] >> (i / 16 * 4) & 15) as f32 * scale + plus);
                    matrix.set_block_of_floats(r, b, &values);
                    continue;
                }
                if kind == Q8 {
                    out.iter_mut().zip(&block[2..]).for_each(|(o, &v)| *o = v as i8);
                } else {
                    for (i, &two) in block[2..].iter().enumerate() {
                        out[i] = (two & 15) as i8 - 8;
                        out[i + 16] = (two >> 4) as i8 - 8;
                    }
                }
                matrix.set_block(r, b, &out, half(0));
            }
        }
        Ok(matrix)
    }
}

/// 128 bytes with the lower four bits of 256 numbers, 64 with the upper two, 16 scales, and the main scale.
fn unpack_six(group: &[u8]) -> [f32; 256] {
    let scale = from_half(u16::from_le_bytes([group[208], group[209]]));
    std::array::from_fn(|i| {
        let (half, quarter, place) = (i / 128, i / 32 % 4, i % 32);
        let low = group[half * 64 + quarter % 2 * 32 + place] >> (quarter / 2 * 4) & 15;
        let high = group[128 + half * 32 + place] >> (quarter * 2) & 3;
        ((high << 4 | low) as f32 - 32.0) * group[192 + i / 16] as i8 as f32 * scale
    })
}

struct Reader<S> {
    source: S,
    at: u64,
    buffer: Vec<u8>,
    buffer_start: usize,
}

impl<S: Source> Reader<S> {
    fn bytes(&mut self, count: usize) -> Result<Vec<u8>> {
        if count as u64 > self.source.size() {
            return Err("the model file is damaged".into());
        }
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            if self.buffer_start == self.buffer.len() {
                self.fill(out.len() as u64)?;
            }
            let part = (count - out.len()).min(self.buffer.len() - self.buffer_start);
            out.extend(&self.buffer[self.buffer_start..][..part]);
            self.buffer_start += part;
        }
        self.at += count as u64;
        Ok(out)
    }

    /// Reads ahead, because asking the disk for four bytes at a time is slow.
    fn fill(&mut self, done: u64) -> Result<()> {
        let mut size = 1 << 16;
        loop {
            self.buffer.resize(size, 0);
            self.buffer_start = 0;
            match self.source.read(self.at + done, &mut self.buffer) {
                Ok(()) => return Ok(()),
                // Close to the end of a small file there is less to read.
                Err(e) if size == 1 => return Err(e),
                Err(_) => size /= 2,
            }
        }
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    fn text(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        Ok(String::from_utf8_lossy(&self.bytes(len)?).into_owned())
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        let mut le = |n: usize| -> Result<[u8; 8]> {
            let mut out = [0; 8];
            out[..n].copy_from_slice(&self.bytes(n)?);
            Ok(out)
        };
        Ok(Value::Number(match kind {
            0 | 7 => le(1)?[0] as f64,
            1 => le(1)?[0] as i8 as f64,
            2 => u64::from_le_bytes(le(2)?) as f64,
            3 => u64::from_le_bytes(le(2)?) as i16 as f64,
            4 | 10 => u64::from_le_bytes(le(if kind == 4 { 4 } else { 8 })?) as f64,
            5 => u64::from_le_bytes(le(4)?) as i32 as f64,
            6 => f32::from_bits(u64::from_le_bytes(le(4)?) as u32) as f64,
            8 => return self.text().map(Value::Text),
            9 => {
                let (inner, count) = (self.u32()?, self.u64()?);
                if inner == 8 {
                    return (0..count).map(|_| self.text()).collect::<Result<_>>().map(Value::Texts);
                }
                for _ in 0..count {
                    self.value(inner)?;
                }
                return Ok(Value::Skipped);
            }
            11 => i64::from_le_bytes(le(8)?) as f64,
            12 => f64::from_le_bytes(le(8)?),
            kind => return Err(format!("the model file has a setting of unknown kind {kind}")),
        }))
    }
}

/// Collects a GGUF file. Matrices are stored with 8 bits per number.
#[derive(Default)]
pub struct Writer {
    settings: Vec<u8>,
    setting_count: u64,
    list: Vec<u8>,
    tensor_count: u64,
    data: Vec<u8>,
}

impl Writer {
    fn key(&mut self, key: &str, kind: u32) {
        put_text(&mut self.settings, key);
        self.settings.extend(kind.to_le_bytes());
        self.setting_count += 1;
    }

    pub fn number(&mut self, key: &str, value: f64) {
        self.key(key, 12);
        self.settings.extend(value.to_le_bytes());
    }

    pub fn text(&mut self, key: &str, value: &str) {
        self.key(key, 8);
        put_text(&mut self.settings, value);
    }

    pub fn texts(&mut self, key: &str, values: &[String]) {
        self.key(key, 9);
        self.settings.extend(8u32.to_le_bytes());
        self.settings.extend((values.len() as u64).to_le_bytes());
        values.iter().for_each(|v| put_text(&mut self.settings, v));
    }

    fn tensor(&mut self, name: &str, shape: &[usize], kind: u32) {
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        put_text(&mut self.list, name);
        self.list.extend((shape.len() as u32).to_le_bytes());
        shape.iter().for_each(|&n| self.list.extend((n as u64).to_le_bytes()));
        self.list.extend(kind.to_le_bytes());
        self.list.extend((self.data.len() as u64).to_le_bytes());
        self.tensor_count += 1;
    }

    pub fn floats(&mut self, name: &str, values: &[f32]) {
        self.tensor(name, &[values.len()], F32);
        values.iter().for_each(|v| self.data.extend(v.to_le_bytes()));
    }

    pub fn matrix(&mut self, name: &str, cols: usize, values: &[f32]) {
        let matrix = Matrix::from_floats(values.len() / cols, cols, values);
        self.tensor(name, &[cols, matrix.rows], Q8);
        for r in 0..matrix.rows {
            for b in 0..cols / BLOCK {
                let (whole, scale) = matrix.block(r, b);
                self.data.extend(to_half(scale).to_le_bytes());
                self.data.extend(whole.map(|v| v as u8));
            }
        }
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(self.tensor_count.to_le_bytes());
        out.extend(self.setting_count.to_le_bytes());
        out.extend(self.settings);
        out.extend(self.list);
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(self.data);
        out
    }
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.bytes());
}

/// Numbers with 16 bits: 1 for the sign, 5 for the exponent, 10 for the digits.
pub fn from_half(h: u16) -> f32 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let (exponent, digits) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
    sign * match exponent {
        0 => digits * 2f32.powi(-24),
        31 if digits == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + digits / 1024.0) * 2f32.powi(e - 15),
    }
}

pub fn to_half(v: f32) -> u16 {
    let sign = if v.is_sign_negative() { 1 << 15 } else { 0 };
    let size = v.abs();
    if size < 2f32.powi(-14) {
        return sign | (size * 2f32.powi(24)).round_ties_even() as u16;
    }
    // Rounding up may carry into the exponent, which is exactly what should happen.
    let bits = size.to_bits() + ((size.to_bits() >> 13 & 1) + 0xFFF);
    sign | ((bits >> 13).saturating_sub(112 << 10)).min(31 << 10) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_numbers_survive_the_round_trip() {
        for h in 0..=u16::MAX {
            let v = from_half(h);
            assert!(v.is_nan() || to_half(v) == h, "{h} {v} {}", to_half(v));
        }
        assert_eq!(to_half(1e9), 31 << 10);
        assert_eq!(from_half(to_half(0.333_33)), 0.333_251_95);
    }

    fn example() -> Vec<u8> {
        let mut w = Writer::default();
        w.number("n", -1.5);
        w.text("t", "hello");
        w.texts("list", &["a".into(), "ü".into()]);
        w.floats("bias", &[1.0, 2.0, 3.0]);
        w.matrix("m", 32, &(0..64).map(|i| i as f32).collect::<Vec<_>>());
        w.finish()
    }

    #[test]
    fn reads_what_it_writes() {
        let bytes = example();
        let mut g = Gguf::open(&bytes[..]).unwrap();
        assert_eq!(g.number("n"), Ok(-1.5));
        assert_eq!(g.text("t"), Ok("hello"));
        assert_eq!(g.take_texts("list").unwrap(), ["a", "ü"]);
        assert_eq!(g.floats("bias").unwrap(), [1.0, 2.0, 3.0]);
        let mut row = [0.0; 32];
        g.matrix("m").unwrap().row_as_floats(1, &mut row);
        assert!(row.iter().enumerate().all(|(i, v)| (v - (32 + i) as f32).abs() < 0.3));
    }

    #[test]
    fn damaged_files_give_an_error_and_no_crash() {
        let good = example();
        for end in 0..good.len() {
            if let Ok(mut g) = Gguf::open(&good[..end]) {
                assert!(g.matrix("m").is_err());
            }
        }
        let mut random = crate::math::Random::new(3);
        for _ in 0..5000 {
            let mut bad = good.clone();
            let at = random.next() as usize % 200;
            bad[at] = random.next() as u8;
            if let Ok(mut g) = Gguf::open(&bad[..]) {
                let _ = (g.matrix("m"), g.floats("bias"));
            }
        }
    }
}
