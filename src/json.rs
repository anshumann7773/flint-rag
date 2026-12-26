//! A small JSON reader and writer, for model descriptions and test data.

use crate::Result;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> Result<Json> {
        let mut parser = Parser { bytes: text.as_bytes(), at: 0, depth: 0 };
        let value = parser.value()?;
        parser.space();
        if parser.at < text.len() { Err(parser.wrong("the end")) } else { Ok(value) }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        if let Json::Text(t) = self { Some(t) } else { None }
    }

    pub fn number(&self) -> Option<f64> {
        if let Json::Number(n) = self { Some(*n) } else { None }
    }

    pub fn list(&self) -> Option<&[Json]> {
        if let Json::List(l) = self { Some(l) } else { None }
    }
}

/// Text in quotation marks, with everything escaped that JSON wants escaped.
pub fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn wrong(&self, expected: &str) -> String {
        format!("JSON: expected {expected} at byte {}", self.at)
    }

    fn space(&mut self) {
        while self.bytes.get(self.at).is_some_and(|b| b.is_ascii_whitespace()) {
            self.at += 1;
        }
    }

    fn eat(&mut self, word: &str) -> Result<()> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(())
        } else {
            Err(self.wrong(word))
        }
    }

    fn value(&mut self) -> Result<Json> {
        self.space();
        match self.bytes.get(self.at) {
            Some(b'{' | b'[') => {
                self.depth += 1;
                if self.depth > 100 {
                    return Err("JSON: nested too deeply".into());
                }
                let value = if self.bytes[self.at] == b'{' { self.object() } else { self.array() };
                self.depth -= 1;
                value
            }
            Some(b'"') => self.string().map(Json::Text),
            Some(b't') => self.eat("true").map(|_| Json::Bool(true)),
            Some(b'f') => self.eat("false").map(|_| Json::Bool(false)),
            Some(b'n') => self.eat("null").map(|_| Json::Null),
            _ => {
                let start = self.at;
                while self.bytes.get(self.at).is_some_and(|b| b"+-.eE0123456789".contains(b)) {
                    self.at += 1;
                }
                let digits = std::str::from_utf8(&self.bytes[start..self.at]).unwrap();
                digits.parse().map(Json::Number).map_err(|_| self.wrong("a value"))
            }
        }
    }

    fn array(&mut self) -> Result<Json> {
        self.eat("[")?;
        let mut items = vec![];
        self.space();
        if self.eat("]").is_ok() {
            return Ok(Json::List(items));
        }
        loop {
            items.push(self.value()?);
            self.space();
            if self.eat(",").is_err() {
                self.eat("]")?;
                return Ok(Json::List(items));
            }
        }
    }

    fn object(&mut self) -> Result<Json> {
        self.eat("{")?;
        let mut entries = vec![];
        self.space();
        if self.eat("}").is_ok() {
            return Ok(Json::Object(entries));
        }
        loop {
            self.space();
            let key = self.string()?;
            self.space();
            self.eat(":")?;
            entries.push((key, self.value()?));
            self.space();
            if self.eat(",").is_err() {
                self.eat("}")?;
                return Ok(Json::Object(entries));
            }
        }
    }

    fn string(&mut self) -> Result<String> {
        self.eat("\"")?;
        let mut out = vec![];
        loop {
            let byte = *self.bytes.get(self.at).ok_or("JSON: a text never ends")?;
            self.at += 1;
            match byte {
                b'"' => return String::from_utf8(out).map_err(|_| "JSON: not UTF-8".into()),
                b'\\' => {
                    let escaped = *self.bytes.get(self.at).ok_or("JSON: a text never ends")?;
                    self.at += 1;
                    let c = match escaped {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'u' => self.unicode()?,
                        other => other as char,
                    };
                    out.extend(c.encode_utf8(&mut [0; 4]).bytes());
                }
                byte => out.push(byte),
            }
        }
    }

    fn unicode(&mut self) -> Result<char> {
        let first = self.hex4()?;
        // Characters outside the first 65,536 are written as two halves.
        if (0xD800..0xDC00).contains(&first) && self.eat("\\u").is_ok() {
            let second = self.hex4()?;
            let code = 0x10000 + ((first - 0xD800) << 10) + (second.wrapping_sub(0xDC00) & 0x3FF);
            return Ok(char::from_u32(code).unwrap_or('\u{FFFD}'));
        }
        Ok(char::from_u32(first).unwrap_or('\u{FFFD}'))
    }

    fn hex4(&mut self) -> Result<u32> {
        let digits = self.bytes.get(self.at..self.at + 4).ok_or("JSON: a text never ends")?;
        self.at += 4;
        let digits = std::str::from_utf8(digits).map_err(|_| self.wrong("four hex digits"))?;
        u32::from_str_radix(digits, 16).map_err(|_| self.wrong("four hex digits"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_it_writes() {
        let text = "a \"quote\", a \\, a\nnew line, a \u{1} and an 🦊";
        assert_eq!(Json::parse(&quote(text)).unwrap().text(), Some(text));
    }

    #[test]
    fn reads_all_kinds_of_values() {
        let v = Json::parse(r#" {"a": [1, -2.5e3, true, null, []], "b": {"c": "\ud83e\udd8a\u00e9"}} "#).unwrap();
        assert_eq!(v.get("a").unwrap().list().unwrap()[1].number(), Some(-2500.0));
        assert_eq!(v.get("b").unwrap().get("c").unwrap().text(), Some("🦊é"));
    }

    #[test]
    fn refuses_broken_input() {
        for bad in ["", "{", "[1,]", "\"abc", "{\"a\" 1}", "1 2", "tru", "\"\\u12", &"[".repeat(100_000)] {
            assert!(Json::parse(bad).is_err(), "{bad:.10}");
        }
    }
}
