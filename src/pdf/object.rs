//! The building blocks of a PDF file: numbers, names, texts, lists, dictionaries and streams.

use super::inflate::inflate;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Object {
    Null,
    Number(f64),
    Name(String),
    Text(Vec<u8>),
    List(Vec<Object>),
    Dictionary(HashMap<String, Object>),
    /// Points to a numbered object somewhere else in the file.
    Reference(u32),
    /// A command of a page, such as "show this text".
    Word(String),
}

pub struct Lexer<'a> {
    pub data: &'a [u8],
    pub at: usize,
}

fn is_space(b: u8) -> bool {
    matches!(b, 0 | 9 | 10 | 12 | 13 | 32)
}

fn is_mark(b: u8) -> bool {
    b"()<>[]{}/%".contains(&b)
}

impl Lexer<'_> {
    fn peek(&self, ahead: usize) -> u8 {
        self.data.get(self.at + ahead).copied().unwrap_or(0)
    }

    pub fn skip_space(&mut self) {
        while self.at < self.data.len() {
            if self.peek(0) == b'%' {
                while self.at < self.data.len() && !matches!(self.peek(0), 10 | 13) {
                    self.at += 1;
                }
            } else if is_space(self.peek(0)) {
                self.at += 1;
            } else {
                return;
            }
        }
    }

    /// The next object, or `None` at the end. References are only understood outside of pages.
    pub fn next(&mut self, depth: usize) -> Option<Object> {
        self.skip_space();
        if self.at >= self.data.len() || depth > 60 {
            return None;
        }
        match (self.peek(0), self.peek(1)) {
            (b'<', b'<') => {
                self.at += 2;
                Some(self.dictionary(depth))
            }
            (b'<', _) => Some(Object::Text(self.hex())),
            (b'(', _) => Some(Object::Text(self.text())),
            (b'/', _) => {
                self.at += 1;
                Some(Object::Name(self.name()))
            }
            (b'[', _) => {
                self.at += 1;
                let mut items = vec![];
                loop {
                    self.skip_space();
                    if self.at >= self.data.len() || self.peek(0) == b']' {
                        self.at += 1;
                        return Some(Object::List(items));
                    }
                    items.push(self.next(depth + 1)?);
                }
            }
            (b, _) if is_mark(b) => {
                self.at += 1;
                Some(Object::Null)
            }
            _ => Some(self.word()),
        }
    }

    fn dictionary(&mut self, depth: usize) -> Object {
        let mut entries = HashMap::new();
        loop {
            self.skip_space();
            if self.at >= self.data.len() || self.peek(0) == b'>' {
                self.at += 2;
                return Object::Dictionary(entries);
            }
            let Some(key) = self.next(depth + 1) else { return Object::Dictionary(entries) };
            if let Object::Name(key) = key {
                self.skip_space();
                if self.peek(0) != b'>' || self.peek(1) != b'>' {
                    entries.insert(key, self.next(depth + 1).unwrap_or(Object::Null));
                }
            }
        }
    }

    fn name(&mut self) -> String {
        let mut out = vec![];
        while self.at < self.data.len() && !is_space(self.peek(0)) && !is_mark(self.peek(0)) {
            let code = (self.peek(0) == b'#').then(|| hex_digit(self.peek(1)).zip(hex_digit(self.peek(2)))).flatten();
            match code {
                Some((a, b)) => {
                    out.push(a * 16 + b);
                    self.at += 3;
                }
                None => {
                    out.push(self.peek(0));
                    self.at += 1;
                }
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn hex(&mut self) -> Vec<u8> {
        self.at += 1;
        let mut digits = vec![];
        while self.at < self.data.len() && self.peek(0) != b'>' {
            digits.extend(hex_digit(self.peek(0)));
            self.at += 1;
        }
        self.at += 1;
        digits.chunks(2).map(|d| d[0] * 16 + d.get(1).unwrap_or(&0)).collect()
    }

    fn text(&mut self) -> Vec<u8> {
        self.at += 1;
        let (mut out, mut open) = (vec![], 1);
        while self.at < self.data.len() {
            let byte = self.peek(0);
            self.at += 1;
            match byte {
                b'(' => open += 1,
                b')' => {
                    open -= 1;
                    if open == 0 {
                        break;
                    }
                }
                b'\\' => {
                    let escaped = self.peek(0);
                    self.at += 1;
                    match escaped {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' | b'f' | b'\n' => (),
                        b'\r' => self.at += (self.peek(0) == b'\n') as usize,
                        b'0'..=b'7' => {
                            let mut code = (escaped - b'0') as u32;
                            for _ in 0..2 {
                                if matches!(self.peek(0), b'0'..=b'7') && self.at < self.data.len() {
                                    code = code * 8 + (self.peek(0) - b'0') as u32;
                                    self.at += 1;
                                }
                            }
                            out.push(code as u8);
                        }
                        other => out.push(other),
                    }
                    continue;
                }
                _ => (),
            }
            out.push(byte);
        }
        out
    }

    fn word(&mut self) -> Object {
        let start = self.at;
        while self.at < self.data.len() && !is_space(self.peek(0)) && !is_mark(self.peek(0)) {
            self.at += 1;
        }
        let word = String::from_utf8_lossy(&self.data[start..self.at]).into_owned();
        let Ok(number) = word.parse::<f64>() else {
            return if word == "null" { Object::Null } else { Object::Word(word) };
        };
        // "12 0 R" is a reference to object 12.
        if word.bytes().all(|b| b.is_ascii_digit()) {
            let digits = self.data[self.at..].iter().skip(1).take_while(|b| b.is_ascii_digit()).count();
            let rest = &self.data[(self.at + 1 + digits).min(self.data.len())..];
            if digits > 0 && is_space(self.peek(0)) && rest.len() > 1 && is_space(rest[0]) && rest[1] == b'R'
                && rest.get(2).is_none_or(|&b| is_space(b) || is_mark(b))
            {
                self.at += 3 + digits;
                return Object::Reference(number as u32);
            }
        }
        Object::Number(number)
    }
}

fn hex_digit(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|d| d as u8)
}

impl Object {
    pub fn number(&self) -> Option<f64> {
        if let Object::Number(n) = self { Some(*n) } else { None }
    }

    pub fn name(&self) -> Option<&str> {
        if let Object::Name(n) = self { Some(n) } else { None }
    }

    pub fn list(&self) -> &[Object] {
        if let Object::List(l) = self { l } else { &[] }
    }
}

/// All objects of a file. The table of contents of a PDF is often wrong, so the file is simply
/// searched for objects from beginning to end. A later version of an object replaces an earlier one.
pub struct File<'a> {
    data: &'a [u8],
    objects: HashMap<u32, Object>,
    /// Where the raw data of a stream begins.
    streams: HashMap<u32, usize>,
    pub encrypted: bool,
}

impl<'a> File<'a> {
    pub fn read(data: &'a [u8]) -> Self {
        let mut file = File { data, objects: HashMap::new(), streams: HashMap::new(), encrypted: false };
        let mut at = 0;
        while let Some(found) = find(&data[at..], b"obj") {
            at += found + 3;
            let Some(number) = object_number(&data[..at - 3]) else { continue };
            let mut lexer = Lexer { data, at };
            let Some(object) = lexer.next(0) else { continue };
            lexer.skip_space();
            file.streams.remove(&number);
            if data[lexer.at.min(data.len())..].starts_with(b"stream") {
                let start = lexer.at + 6;
                let line_end = data[start..].iter().take(2).take_while(|b| matches!(b, 10 | 13)).count();
                file.streams.insert(number, start + line_end);
                // Skip the data, which may contain anything.
                let end = file.stream_len(&object, start + line_end);
                at = start + line_end + end;
            } else {
                at = lexer.at.min(data.len()).max(at);
            }
            file.objects.insert(number, object);
        }
        file.encrypted = find(data, b"/Encrypt").is_some();
        file.unpack_object_streams();
        file
    }

    /// The stated length, if "endstream" really follows, and else the next "endstream".
    fn stream_len(&self, object: &Object, start: usize) -> usize {
        let stated = self.get(object, "Length").and_then(|l| l.number()).unwrap_or(0.0) as usize;
        let after = self.data.get(start.saturating_add(stated)..).unwrap_or(&[]);
        let space = after.iter().take_while(|&&b| is_space(b)).count();
        if stated > 0 && after[space..].starts_with(b"endstream") {
            return stated;
        }
        find(&self.data[start..], b"endstream").unwrap_or(self.data.len() - start)
    }

    /// Newer files keep many small objects together in one compressed stream.
    fn unpack_object_streams(&mut self) {
        let mut packs: Vec<u32> = self.objects.iter()
            .filter(|(_, o)| self.get(o, "Type").is_some_and(|t| t.name() == Some("ObjStm")))
            .map(|(n, _)| *n).collect();
        packs.sort();
        for pack in packs {
            let data = self.stream(pack);
            let first = self.get(&self.objects[&pack], "First").and_then(|f| f.number()).unwrap_or(0.0) as usize;
            let mut head = Lexer { data: &data, at: 0 };
            while head.at < first {
                let (Some(Object::Number(number)), Some(Object::Number(offset))) = (head.next(0), head.next(0)) else { break };
                let mut lexer = Lexer { data: &data, at: first.saturating_add(offset as usize) };
                if let Some(object) = lexer.next(0) {
                    self.objects.entry(number as u32).or_insert(object);
                }
            }
        }
    }

    pub fn all(&self) -> impl Iterator<Item = (u32, &Object)> {
        self.objects.iter().map(|(n, o)| (*n, o))
    }

    /// Follows references until something else comes.
    pub fn resolve<'b>(&'b self, mut object: &'b Object) -> &'b Object {
        for _ in 0..20 {
            let Object::Reference(number) = object else { return object };
            object = self.objects.get(number).unwrap_or(&Object::Null);
        }
        &Object::Null
    }

    /// An entry of a dictionary.
    pub fn get<'b>(&'b self, object: &'b Object, key: &str) -> Option<&'b Object> {
        let Object::Dictionary(entries) = self.resolve(object) else { return None };
        entries.get(key).map(|o| self.resolve(o)).filter(|o| **o != Object::Null)
    }

    /// An entry of a dictionary without following it, to learn its number.
    pub fn entry<'b>(&'b self, object: &'b Object, key: &str) -> Option<&'b Object> {
        if let Object::Dictionary(entries) = self.resolve(object) { entries.get(key) } else { None }
    }

    /// The unpacked data of a stream. Pictures and unknown packings give nothing.
    pub fn stream(&self, number: u32) -> Vec<u8> {
        let (Some(&start), Some(object)) = (self.streams.get(&number), self.objects.get(&number)) else { return vec![] };
        let mut data = self.data[start..start + self.stream_len(object, start)].to_vec();
        let filters = match self.get(object, "Filter") {
            Some(Object::List(filters)) => filters.iter().map(|f| self.resolve(f)).collect(),
            Some(filter) => vec![filter],
            None => vec![],
        };
        for filter in filters {
            data = match filter.name() {
                Some("FlateDecode" | "Fl") => inflate(&data),
                Some("ASCIIHexDecode" | "AHx") => Lexer { data: &[b"<", &data[..]].concat(), at: 0 }.hex(),
                Some("ASCII85Decode" | "A85") => ascii85(&data),
                _ => return vec![],
            };
        }
        data
    }
}

/// The number in front of "0 obj".
fn object_number(before: &[u8]) -> Option<u32> {
    let mut words = before.rsplit(|&b| is_space(b)).filter(|w| !w.is_empty());
    let generation = words.next()?;
    let number = words.next()?;
    if !generation.iter().all(u8::is_ascii_digit) {
        return None;
    }
    // The end of the object before may stick to the number.
    let digits = number.iter().rev().take_while(|b| b.is_ascii_digit()).count();
    std::str::from_utf8(&number[number.len() - digits..]).ok()?.parse().ok()
}

pub fn find(data: &[u8], what: &[u8]) -> Option<usize> {
    data.windows(what.len()).position(|w| w == what)
}

fn ascii85(data: &[u8]) -> Vec<u8> {
    let mut out = vec![];
    let mut group = vec![];
    for &b in data.iter().filter(|b| !is_space(**b)) {
        match b {
            b'z' if group.is_empty() => out.extend([0; 4]),
            b'!'..=b'u' => group.push((b - b'!') as u32),
            _ => break,
        }
        if group.len() == 5 {
            out.extend(group.drain(..).fold(0u32, |n, d| n.wrapping_mul(85).wrapping_add(d)).to_be_bytes());
        }
    }
    if group.len() > 1 {
        let kept = group.len() - 1;
        group.resize(5, 84);
        out.extend(&group.iter().fold(0u32, |n, d| n.wrapping_mul(85).wrapping_add(*d)).to_be_bytes()[..kept]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_all_kinds_of_objects() {
        let mut lexer = Lexer { data: br"<< /A 12 0 R /B [1 -2.5 (a\)\101(b)) <414>] /C#20D true >> Tj", at: 0 };
        let object = lexer.next(0).unwrap();
        let file = File::read(b"");
        assert_eq!(file.entry(&object, "A"), Some(&Object::Reference(12)));
        let list = [Object::Number(1.0), Object::Number(-2.5), Object::Text(b"a)A(b)".to_vec()), Object::Text(b"A@".to_vec())];
        assert_eq!(file.entry(&object, "B").unwrap().list(), list);
        assert_eq!(file.entry(&object, "C D"), Some(&Object::Word("true".into())));
        assert_eq!(lexer.next(0), Some(Object::Word("Tj".into())));
        assert_eq!(lexer.next(0), None);
    }

    #[test]
    fn unpacks_ascii85() {
        assert_eq!(ascii85(b"9jqo^BlbD-BleB1DJ+*+F(f,q~>"), b"Man is distinguished");
    }
}
