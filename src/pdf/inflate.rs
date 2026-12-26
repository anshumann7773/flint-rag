//! Unpacks zlib data, the compression inside PDF files (RFC 1950 and 1951).

use crate::Result;

/// A small file can unpack to something enormous. This much text is more than any book.
const LARGEST: usize = 256 << 20;

const LENGTH_START: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_BITS: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DISTANCE_START: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193,
    12289, 16385, 24577,
];
const DISTANCE_BITS: [u8; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    held: u64,
    count: u32,
}

impl Bits<'_> {
    fn take(&mut self, count: u32) -> Result<u32> {
        while self.count < count {
            let byte = *self.data.get(self.at).ok_or("compressed data is cut off")?;
            self.held |= (byte as u64) << self.count;
            self.at += 1;
            self.count += 8;
        }
        let value = self.held & ((1 << count) - 1);
        self.held >>= count;
        self.count -= count;
        Ok(value as u32)
    }
}

/// A Huffman code: frequent symbols have short codes. Only the number of codes of each length and
/// the symbols in order are needed to read it.
struct Code {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Code {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0; 16];
        lengths.iter().for_each(|&l| counts[l as usize] += 1);
        counts[0] = 0;
        let mut symbols: Vec<u16> = (0..lengths.len() as u16).filter(|&s| lengths[s as usize] > 0).collect();
        symbols.sort_by_key(|&s| lengths[s as usize]);
        Code { counts, symbols }
    }

    fn read(&self, bits: &mut Bits) -> Result<usize> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for count in &self.counts[1..] {
            code |= bits.take(1)? as i32;
            let count = *count as i32;
            if code - first < count {
                return Ok(self.symbols[(index + code - first) as usize] as usize);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("compressed data is damaged".into())
    }
}

/// Unpacks as much as possible. Many PDF files end their data wrongly, so what was read before an
/// error is kept.
pub fn inflate(data: &[u8]) -> Vec<u8> {
    let mut out = vec![];
    if data.len() > 2 {
        let _ = blocks(&mut Bits { data, at: 2, held: 0, count: 0 }, &mut out);
    }
    out
}

fn blocks(bits: &mut Bits, out: &mut Vec<u8>) -> Result<()> {
    loop {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => {
                bits.take(bits.count % 8)?;
                let length = bits.take(16)?;
                bits.take(16)?;
                for _ in 0..length {
                    out.push(bits.take(8)? as u8);
                }
            }
            1 => {
                let lengths: Vec<u8> = (0..288).map(|i| match i { 0..144 => 8, 144..256 => 9, 256..280 => 7, _ => 8 }).collect();
                symbols(bits, &Code::new(&lengths), &Code::new(&[5; 30]), out)?;
            }
            2 => {
                let (literals, distances) = read_codes(bits)?;
                symbols(bits, &literals, &distances, out)?;
            }
            _ => return Err("compressed data is damaged".into()),
        }
        if last {
            return Ok(());
        }
    }
}

/// The two codes of a block are themselves written in a third code.
fn read_codes(bits: &mut Bits) -> Result<(Code, Code)> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let (literals, distances, count) = (bits.take(5)? as usize + 257, bits.take(5)? as usize + 1, bits.take(4)? as usize + 4);
    let mut lengths = [0; 19];
    for &place in &ORDER[..count] {
        lengths[place] = bits.take(3)? as u8;
    }
    let code = Code::new(&lengths);
    let mut lengths: Vec<u8> = vec![];
    while lengths.len() < literals + distances {
        let (value, times) = match code.read(bits)? {
            16 => (*lengths.last().ok_or("compressed data is damaged")?, 3 + bits.take(2)?),
            17 => (0, 3 + bits.take(3)?),
            18 => (0, 11 + bits.take(7)?),
            length => (length as u8, 1),
        };
        lengths.extend((0..times).map(|_| value));
    }
    Ok((Code::new(&lengths[..literals]), Code::new(&lengths[literals..literals + distances])))
}

fn symbols(bits: &mut Bits, literals: &Code, distances: &Code, out: &mut Vec<u8>) -> Result<()> {
    loop {
        match literals.read(bits)? {
            symbol @ 0..256 => out.push(symbol as u8),
            256 => return Ok(()),
            symbol => {
                let i = symbol - 257;
                let length = *LENGTH_START.get(i).ok_or("compressed data is damaged")? as usize + bits.take(LENGTH_BITS[i] as u32)? as usize;
                let i = distances.read(bits)?;
                let distance = *DISTANCE_START.get(i).ok_or("compressed data is damaged")? as usize + bits.take(DISTANCE_BITS[i] as u32)? as usize;
                let from = out.len().checked_sub(distance).ok_or("compressed data is damaged")?;
                (from..from + length).for_each(|i| out.push(out[i]));
            }
        }
        if out.len() > LARGEST {
            return Err("this unpacks to too much".into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_what_zlib_packed() {
        // zlib.compress(b"flint and steel, flint and steel, spark!")
        let packed = [
            120, 156, 75, 203, 201, 204, 43, 81, 72, 204, 75, 81, 40, 46, 73, 77, 205, 209, 81, 72, 67, 23, 40, 46, 72, 44, 202, 86,
            4, 0, 40, 139, 14, 53,
        ];
        assert_eq!(inflate(&packed), b"flint and steel, flint and steel, spark!");
        assert_eq!(inflate(&packed[..11]), b"flint an");
        let mut random = crate::math::Random::new(1);
        for _ in 0..3000 {
            let mut bad = packed;
            bad[2 + random.next() as usize % 25] = random.next() as u8;
            inflate(&bad);
        }
    }
}
