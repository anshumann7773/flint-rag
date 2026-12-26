//! Gets the text out of PDF files.
//!
//! A PDF doesn't contain text, it contains commands such as "put these shapes at this place". So
//! words, lines and paragraphs have to be found again from the places of the letters.

mod font;
mod inflate;
mod object;

use crate::Result;
use font::Font;
use object::{File, Lexer, Object};
use std::collections::{HashMap, HashSet};

/// Returns the text with an empty line between paragraphs, and `#` in front of headings.
pub fn text(data: &[u8]) -> Result<String> {
    if !data[..data.len().min(1024)].windows(4).any(|w| w == b"%PDF") {
        return Err("this is not a PDF file".into());
    }
    let file = File::read(data);
    if file.encrypted {
        return Err("this PDF is protected with a password or encryption".into());
    }
    let mut pages = vec![];
    match file.all().find(|(_, o)| file.get(o, "Type").and_then(|t| t.name()) == Some("Catalog")) {
        Some((_, catalog)) => collect(&file, file.entry(catalog, "Pages"), &Object::Null, 0, &mut pages),
        None => return Err("this PDF has no pages".into()),
    }
    let lines: Vec<Vec<Line>> = pages.iter().map(|(page, resources)| read_page(&file, page, resources)).collect();
    let text = write(lines);
    if text.trim().is_empty() {
        return Err("this PDF has no text in it, perhaps it is a scan".into());
    }
    Ok(text)
}

/// Pages are in a tree, and take over the resources (such as fonts) from the branch they are on.
fn collect<'a>(file: &'a File, node: Option<&'a Object>, above: &'a Object, depth: usize, pages: &mut Vec<(&'a Object, &'a Object)>) {
    let Some(node) = node.map(|n| file.resolve(n)) else { return };
    let resources = file.get(node, "Resources").unwrap_or(above);
    match file.get(node, "Kids") {
        Some(kids) if depth < 40 && pages.len() < 20_000 => {
            kids.list().iter().for_each(|kid| collect(file, Some(kid), resources, depth + 1, pages));
        }
        _ => pages.push((node, resources)),
    }
}

/// Six numbers that say how to move, scale and turn: x' = ax + cy + e, y' = bx + dy + f.
type Placement = [f64; 6];

const UNCHANGED: Placement = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

fn combine(a: Placement, b: Placement) -> Placement {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

#[derive(Default)]
struct Line {
    text: String,
    size: f64,
    y: f64,
    /// Where the last letter ends.
    end: f64,
}

#[derive(Clone)]
struct State {
    placement: Placement,
    font: String,
    size: f64,
    letter_space: f64,
    word_space: f64,
    stretch: f64,
    line_height: f64,
    rise: f64,
}

struct Page<'a> {
    file: &'a File<'a>,
    lines: Vec<Line>,
    text: Placement,
    line_start: Placement,
}

fn read_page(file: &File, page: &Object, resources: &Object) -> Vec<Line> {
    let mut data = vec![];
    let contents = match file.entry(page, "Contents") {
        Some(reference @ Object::Reference(_)) => match file.resolve(reference) {
            Object::List(parts) => parts.clone(),
            _ => vec![reference.clone()],
        },
        Some(Object::List(parts)) => parts.clone(),
        _ => vec![],
    };
    for part in contents {
        if let Object::Reference(number) = part {
            data.extend(file.stream(number));
            data.push(b'\n');
        }
    }
    let mut page = Page { file, lines: vec![], text: UNCHANGED, line_start: UNCHANGED };
    let state = State {
        placement: UNCHANGED, font: String::new(), size: 1.0, letter_space: 0.0, word_space: 0.0, stretch: 1.0, line_height: 0.0, rise: 0.0,
    };
    page.run(&data, resources, state, 0);
    page.lines
}

impl Page<'_> {
    /// Follows the drawing commands. The values for a command come before it.
    fn run(&mut self, data: &[u8], resources: &Object, mut state: State, depth: usize) {
        let mut fonts: HashMap<String, Font> = HashMap::new();
        let mut saved: Vec<State> = vec![];
        let mut values: Vec<Object> = vec![];
        let mut lexer = Lexer { data, at: 0 };
        while let Some(object) = lexer.next(0) {
            let Object::Word(command) = object else {
                values.push(object);
                continue;
            };
            let n = |i: usize| values.get(i).and_then(|v| v.number()).unwrap_or(0.0);
            let six = || std::array::from_fn(n);
            match command.as_str() {
                "q" if saved.len() < 1000 => saved.push(state.clone()),
                "Q" => state = saved.pop().unwrap_or(state),
                "cm" => state.placement = combine(six(), state.placement),
                "BT" => (self.text, self.line_start) = (UNCHANGED, UNCHANGED),
                "Tf" => {
                    state.font = values.first().and_then(|v| v.name()).unwrap_or("").into();
                    state.size = n(1);
                    if !fonts.contains_key(&state.font) {
                        let font = self.file.get(resources, "Font").and_then(|f| self.file.get(f, &state.font));
                        fonts.insert(state.font.clone(), Font::read(self.file, font.unwrap_or(&Object::Null)));
                    }
                }
                "Tc" => state.letter_space = n(0),
                "Tw" => state.word_space = n(0),
                "Tz" => state.stretch = n(0) / 100.0,
                "TL" => state.line_height = n(0),
                "Ts" => state.rise = n(0),
                "Td" => self.next_line(n(0), n(1)),
                "TD" => {
                    state.line_height = -n(1);
                    self.next_line(n(0), n(1));
                }
                "Tm" => (self.text, self.line_start) = (six(), six()),
                "T*" => self.next_line(0.0, -state.line_height),
                "Tj" | "TJ" | "'" | "\"" => {
                    if command == "\"" {
                        (state.word_space, state.letter_space) = (n(0), n(1));
                    }
                    if command == "'" || command == "\"" {
                        self.next_line(0.0, -state.line_height);
                    }
                    if let Some(font) = fonts.get(&state.font) {
                        self.show(values.last().unwrap_or(&Object::Null), font, &state);
                    }
                }
                "Do" if depth < 8 => {
                    let name = values.first().and_then(|v| v.name()).unwrap_or("");
                    let form = self.file.get(resources, "XObject").and_then(|x| self.file.entry(x, name));
                    if let Some(form @ Object::Reference(number)) = form
                        && self.file.get(form, "Subtype").and_then(|s| s.name()) == Some("Form")
                    {
                        let mut inner = state.clone();
                        if let Some(matrix) = self.file.get(form, "Matrix") {
                            let m = std::array::from_fn(|i| matrix.list().get(i).and_then(|v| v.number()).unwrap_or(0.0));
                            inner.placement = combine(m, inner.placement);
                        }
                        self.run(&self.file.stream(*number), self.file.get(form, "Resources").unwrap_or(resources), inner, depth + 1);
                    }
                }
                // A picture inside the page: jump over its data.
                "ID" => lexer.at += object::find(&data[lexer.at..], b"EI").unwrap_or(data.len() - lexer.at) + 2,
                _ => (),
            }
            values.clear();
        }
    }

    fn next_line(&mut self, x: f64, y: f64) {
        self.line_start = combine([1.0, 0.0, 0.0, 1.0, x, y], self.line_start);
        self.text = self.line_start;
    }

    /// Texts and gaps in turn. Gaps are in thousandths of the font size, to the left.
    fn show(&mut self, what: &Object, font: &Font, state: &State) {
        let parts = if let Object::List(parts) = what { &parts[..] } else { std::slice::from_ref(what) };
        for part in parts {
            match part {
                Object::Number(gap) => self.forward(-gap / 1000.0 * state.size * state.stretch),
                Object::Text(codes) => {
                    for letter in font.letters(codes) {
                        let place = combine(self.text, state.placement);
                        let start = combine([1.0, 0.0, 0.0, 1.0, 0.0, state.rise], place);
                        let space = state.letter_space + if letter.is_space { state.word_space } else { 0.0 };
                        let width = letter.width * state.size * state.stretch;
                        // Sizes on the paper, whatever the page was scaled by.
                        let across = place[0].hypot(place[1]);
                        self.put(letter.text, start[4], start[5], width * across, state.size.abs() * place[2].hypot(place[3]));
                        self.forward(width + space * state.stretch);
                    }
                }
                _ => (),
            }
        }
    }

    fn forward(&mut self, x: f64) {
        self.text = combine([1.0, 0.0, 0.0, 1.0, x, 0.0], self.text);
    }

    /// Adds a letter to the current line, or begins a new one if it stands somewhere else.
    fn put(&mut self, text: &str, x: f64, y: f64, width: f64, size: f64) {
        if text.is_empty() {
            return;
        }
        if text.trim().is_empty() {
            if let Some(line) = self.lines.last_mut()
                && !line.text.ends_with(' ')
            {
                line.text.push(' ');
            }
            return;
        }
        let same_line = self.lines.last().is_some_and(|line| {
            let height = line.size.max(size);
            (y - line.y).abs() < 0.5 * height && x > line.end - 1.5 * height
        });
        if !same_line {
            self.lines.push(Line { y, size, ..Line::default() });
        }
        let line = self.lines.last_mut().unwrap();
        if same_line && x - line.end > 0.17 * size && !line.text.ends_with(' ') {
            line.text.push(' ');
        }
        // Small raised letters should not change what the line is.
        if size > line.size {
            (line.size, line.y) = (size, y);
        }
        line.text.push_str(text);
        line.end = x + width;
    }
}

/// Puts the lines of all pages together to paragraphs.
fn write(mut pages: Vec<Vec<Line>>) -> String {
    pages.iter_mut().flatten().for_each(|line| line.text = line.text.trim().to_string());
    pages.iter_mut().for_each(|page| page.retain(|line| !line.text.is_empty()));
    drop_repeated(&mut pages);

    // The size that most letters have is the size of the normal text.
    let mut sizes: HashMap<i64, usize> = HashMap::new();
    pages.iter().flatten().for_each(|line| *sizes.entry((line.size * 2.0).round() as i64).or_default() += line.text.len());
    let normal = sizes.iter().max_by_key(|(size, letters)| (**letters, **size)).map_or(1.0, |(size, _)| *size as f64 / 2.0);

    // Some texts have one line of space between all lines, so what is far has to be learned as well.
    let steps = pages.iter().flat_map(|page| page.windows(2)).map(|two| (two[0].y - two[1].y) / two[1].size);
    let mut steps: Vec<f64> = steps.filter(|step| (0.5..4.0).contains(step)).collect();
    steps.sort_by(f64::total_cmp);
    let far = 1.4 * steps.get(steps.len() / 4).copied().unwrap_or(1.2);

    let mut out = String::new();
    let mut last: Option<&Line> = None;
    for line in pages.iter().flatten() {
        let is_heading = |l: &Line| l.size > 1.15 * normal && l.text.split_whitespace().count() <= 14 && l.text.chars().any(char::is_alphabetic);
        let heading = is_heading(line);
        let continues = last.is_some_and(|last| {
            let down = last.y - line.y;
            let same_kind = is_heading(last) == heading && (last.size - line.size).abs() < 0.3 * line.size.max(last.size);
            let sentence_goes_on = !last.text.ends_with(['.', '!', '?', ':']);
            // A step up means a new column or page, where a sentence may go on.
            same_kind && (if down > 0.0 { down < far * line.size } else { sentence_goes_on && !heading })
        });
        if !continues {
            out.push_str("\n\n");
            if heading {
                out.push_str(if line.size > 1.5 * normal { "# " } else { "## " });
            }
        } else if out.ends_with('-') && line.text.starts_with(char::is_lowercase) {
            out.pop(); // a word that was divided at the end of the line
        } else {
            out.push(' ');
        }
        out.push_str(&line.text);
        last = Some(line);
    }
    out.trim().to_string()
}

/// Removes page numbers, and lines that are at the edge of most pages, such as the title of the book.
fn drop_repeated(pages: &mut [Vec<Line>]) {
    let plain = |line: &Line| line.text.chars().filter(|c| !c.is_ascii_digit() && !c.is_whitespace()).collect::<String>();
    let at_edge = |i: usize, count: usize| i < 2 || i + 2 >= count;
    let mut seen: HashMap<String, usize> = HashMap::new();
    for page in pages.iter() {
        let edge = page.iter().enumerate().filter(|(i, _)| at_edge(*i, page.len()));
        let lines: HashSet<String> = edge.map(|(_, line)| plain(line)).collect();
        lines.into_iter().for_each(|line| *seen.entry(line).or_default() += 1);
    }
    let many = pages.len();
    for page in pages {
        let mut place = 0..page.len();
        let count = page.len();
        page.retain(|line| {
            let line = plain(line);
            let repeated = many >= 4 && line.len() < 100 && seen.get(&line).is_some_and(|times| times * 2 > many);
            !at_edge(place.next().unwrap(), count) || !(line.is_empty() || repeated)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(page: &str) -> Vec<u8> {
        format!(
            "%PDF-1.4\n1 0 obj <</Type/Catalog/Pages 2 0 R>> endobj\n2 0 obj <</Type/Pages/Kids[3 0 R]>> endobj\n\
             3 0 obj <</Type/Page/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>> endobj\n\
             4 0 obj <</Length {}>> stream\n{page}\nendstream endobj\n\
             5 0 obj <</Type/Font/Subtype/Type1/Encoding<</Differences[1/fi/eacute]>>>> endobj",
            page.len()
        ).into_bytes()
    }

    #[test]
    fn lines_become_paragraphs() {
        let page = "BT /F 20 Tf 50 700 Td (Making fire) Tj /F 10 Tf 0 -30 Td [(Hit the )-10(stone) -400 (and light a cam-)] TJ \
                    0 -12 Td (p\\001re, caf\\002.) Tj 0 -30 Td (New paragraph.) Tj ET";
        assert_eq!(text(&example(page)).unwrap(), "# Making fire\n\nHit the stone and light a campfire, café.\n\nNew paragraph.");
    }

    #[test]
    fn says_what_is_wrong() {
        assert!(text(b"hello").unwrap_err().contains("not a PDF"));
        assert!(text(&example("")).unwrap_err().contains("scan"));
        assert!(text(b"%PDF-1.4 /Encrypt").unwrap_err().contains("protected"));
    }

    #[test]
    fn damaged_files_do_not_crash() {
        let good = example("BT /F 10 Tf 50 700 Td (Some text) Tj T* (more) ' ET q 1 0 0 1 0 0 cm Q");
        let mut random = crate::math::Random::new(6);
        for _ in 0..5000 {
            let mut bad = good.clone();
            for _ in 0..3 {
                let at = random.next() as usize % bad.len();
                bad[at] = random.next() as u8;
            }
            bad.truncate(bad.len() - random.next() as usize % 50);
            let _ = text(&bad);
        }
    }
}
