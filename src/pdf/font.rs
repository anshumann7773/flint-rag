//! Finds out which letters the codes on a page stand for, and how wide they are.

use super::object::{File, Lexer, Object};
use std::collections::HashMap;

/// The codes from 128 to 159 in Windows files. The rest is the same as in Unicode.
const WINDOWS: &str = "€\u{81}‚ƒ„…†‡ˆ‰Š‹Œ\u{8d}Ž\u{8f}\u{90}‘’“”•–—˜™š›œ\u{9d}žŸ";
/// The codes from 128 in files from old Macs.
const MAC: &str = "ÄÅÇÉÑÖÜáàâäãåçéèêëíìîïñóòôöõúùûü†°¢£§•¶ß®©™´¨≠ÆØ∞±≤≥¥µ∂∑∏π∫ªºΩæø¿¡¬√ƒ≈∆«»…\u{a0}ÀÃÕŒœ–—“”‘’÷◊ÿŸ⁄€‹›ﬁﬂ‡·‚„‰ÂÊÁËÈÍÎÏÌÓÔ\u{f8ff}ÒÚÛÙıˆ˜¯˘˙˚¸˝˛ˇ";

pub struct Font {
    letters: HashMap<u32, String>,
    widths: HashMap<u32, f64>,
    usual_width: f64,
    /// Fonts with many characters use two bytes for each.
    two_bytes: bool,
}

pub struct Letter<'a> {
    pub text: &'a str,
    /// As part of the font size.
    pub width: f64,
    pub is_space: bool,
}

impl Font {
    pub fn read(file: &File, font: &Object) -> Self {
        let two_bytes = file.get(font, "Subtype").and_then(|s| s.name()) == Some("Type0");
        let mut out = Font { letters: HashMap::new(), widths: HashMap::new(), usual_width: 0.5, two_bytes };
        if two_bytes {
            let inner = file.get(font, "DescendantFonts").and_then(|d| d.list().first()).map(|d| file.resolve(d));
            if let Some(inner) = inner {
                out.usual_width = file.get(inner, "DW").and_then(|w| w.number()).unwrap_or(1000.0) / 1000.0;
                out.read_wide_widths(file, file.get(inner, "W").map_or(&[], |w| w.list()));
            }
        } else {
            out.read_encoding(file, font);
            let first = file.get(font, "FirstChar").and_then(|f| f.number()).unwrap_or(0.0) as u32;
            // Type 3 fonts measure in units of their own.
            let unit = file.get(font, "FontMatrix").and_then(|m| m.list().first()?.number()).unwrap_or(0.001);
            for (i, width) in file.get(font, "Widths").map_or(&[][..], |w| w.list()).iter().enumerate() {
                if let Some(width) = file.resolve(width).number() {
                    out.widths.insert(first.saturating_add(i as u32), width * unit);
                }
            }
        }
        if let Some(Object::Reference(number)) = file.entry(font, "ToUnicode") {
            out.read_letter_table(&file.stream(*number));
        }
        out
    }

    /// `[1 [500 600] 10 20 750]`: code 1 is 500 wide, 2 is 600, and 10 to 20 are 750.
    fn read_wide_widths(&mut self, file: &File, list: &[Object]) {
        let mut items = list.iter().map(|o| file.resolve(o));
        while let (Some(Object::Number(first)), Some(second)) = (items.next(), items.next()) {
            let first = *first as u32;
            match second {
                Object::List(widths) => {
                    for (code, width) in (first..).zip(widths) {
                        self.widths.insert(code, width.number().unwrap_or(500.0) / 1000.0);
                    }
                }
                Object::Number(last) => {
                    let width = items.next().and_then(|w| w.number()).unwrap_or(500.0) / 1000.0;
                    (first..=(*last as u32).min(first.saturating_add(65535))).for_each(|c| _ = self.widths.insert(c, width));
                }
                _ => return,
            }
        }
    }

    fn read_encoding(&mut self, file: &File, font: &Object) {
        let encoding = file.get(font, "Encoding");
        let base = encoding.and_then(|e| e.name().or(file.get(e, "BaseEncoding").and_then(|b| b.name())));
        for code in 32..=255u8 {
            let c = match code {
                128.. if base == Some("MacRomanEncoding") => MAC.chars().nth(code as usize - 128),
                128..160 => WINDOWS.chars().nth(code as usize - 128),
                _ => Some(code as char),
            };
            self.letters.extend(c.filter(|c| !c.is_control()).map(|c| (code as u32, c.to_string())));
        }
        // Files made with LaTeX often don't say that their fonts have joined letters at these codes.
        for first in [11, 27] {
            self.letters.extend((first..).zip(["ff", "fi", "fl", "ffi", "ffl"].map(String::from)));
        }
        // Changes to the table: a number, and then names for that code and the following ones.
        let mut code = 0;
        for item in encoding.and_then(|e| file.get(e, "Differences")).map_or(&[][..], |d| d.list()) {
            match file.resolve(item) {
                Object::Number(n) => code = *n as u32,
                Object::Name(name) => {
                    match letter_by_name(name) {
                        Some(text) => self.letters.insert(code, text),
                        None => self.letters.remove(&code),
                    };
                    code = code.saturating_add(1);
                }
                _ => (),
            }
        }
    }

    /// Good files bring a table from codes to letters.
    fn read_letter_table(&mut self, data: &[u8]) {
        let number = |bytes: &[u8]| bytes.iter().take(4).fold(0u32, |n, b| n << 8 | *b as u32);
        let mut lexer = Lexer { data, at: 0 };
        let mut held: Vec<Object> = vec![];
        while let Some(object) = lexer.next(0) {
            let Object::Word(word) = &object else {
                held.push(object);
                continue;
            };
            match word.as_str() {
                "endbfchar" => {
                    for pair in held.as_chunks::<2>().0 {
                        if let [Object::Text(code), Object::Text(text)] = pair {
                            self.letters.insert(number(code), utf16(text));
                        }
                    }
                }
                "endbfrange" => {
                    for three in held.as_chunks::<3>().0 {
                        let [Object::Text(first), Object::Text(last), to] = three else { continue };
                        let first = number(first);
                        for code in first..=number(last).min(first.saturating_add(65535)) {
                            let text = match to {
                                Object::Text(text) => {
                                    // The last letter counts up.
                                    let mut text = text.clone();
                                    let n = text.len();
                                    if n >= 2 {
                                        let end = u16::from_be_bytes([text[n - 2], text[n - 1]]).wrapping_add((code - first) as u16);
                                        text[n - 2..].copy_from_slice(&end.to_be_bytes());
                                    }
                                    utf16(&text)
                                }
                                Object::List(texts) => match texts.get((code - first) as usize) {
                                    Some(Object::Text(text)) => utf16(text),
                                    _ => break,
                                },
                                _ => break,
                            };
                            self.letters.insert(code, text);
                        }
                    }
                }
                _ => (),
            }
            held.clear();
        }
    }

    pub fn letters(&self, codes: &[u8]) -> Vec<Letter<'_>> {
        codes.chunks(if self.two_bytes { 2 } else { 1 }).map(|bytes| {
            let code = bytes.iter().fold(0u32, |n, b| n << 8 | *b as u32);
            Letter {
                text: self.letters.get(&code).map_or("", String::as_str),
                width: *self.widths.get(&code).unwrap_or(&self.usual_width),
                is_space: bytes == [32],
            }
        }).collect()
    }
}

fn utf16(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes.chunks(2).map(|b| b.iter().fold(0, |n, b| n << 8 | *b as u16)).collect();
    String::from_utf16_lossy(&units).replace(['\0', '\u{FFFD}'], "")
}

/// Letters have names such as "eacute". glyphs.txt has the names that are not one letter long.
fn letter_by_name(name: &str) -> Option<String> {
    let name = name.split('.').next().unwrap_or(name);
    if name == "space" || name == "nbspace" {
        return Some(" ".into());
    }
    if name.chars().count() == 1 {
        return Some(name.into());
    }
    let code = name.strip_prefix("uni").and_then(|h| h.get(..4)).or(name.strip_prefix('u'));
    if let Some(c) = code.and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32) {
        return Some(c.into());
    }
    let mut lines = include_str!("glyphs.txt").lines();
    lines.find_map(|line| line.split_once(' ').filter(|(n, _)| *n == name)).map(|(_, text)| text.into())
}
