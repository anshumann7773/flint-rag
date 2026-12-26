//! Ask your documents from the terminal:
//!
//! `flint notes/ report.pdf "When does the contract end?"`
//!
//! Without a question at the end it keeps asking for one. `--save my.flint` keeps the library, so that
//! the next time `flint my.flint` starts at once.

use flint::bert::Bert;
use flint::pdf;
use flint::pool;
use flint::qwen::Qwen;
use flint::rag::{self, Document, Glance, Library};
use std::fs::{self, File};
use std::io::{IsTerminal, Write, stdin, stdout};
use std::path::{Path, PathBuf};
use std::time::Instant;

const KINDS: [&str; 5] = ["pdf", "txt", "md", "markdown", "csv"];
const HELP: &str = "Usage: flint <files or folders> [\"question\"] [--save library.flint]

Reads .pdf, .txt, .md and .csv files, and libraries that were saved with --save.
The models are expected in ./models, or in the folder that FLINT_MODELS names.
Get them with tools/get_models.sh.";

struct Flint {
    library: Library,
    judge: Bert,
    embedder: Bert,
    writer: Qwen,
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

fn run() -> flint::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let mut save = None;
    if let Some(at) = args.iter().position(|a| a == "--save") {
        save = Some(args.drain(at..(at + 2).min(args.len())).nth(1).ok_or("--save needs a file name")?);
    }
    let question = if args.last().is_some_and(|a| !Path::new(a).exists()) { args.pop() } else { None };
    if args.is_empty() {
        return Err(format!("{}: no such file or folder", question.unwrap_or_default()));
    }

    pool::start(std::thread::available_parallelism().map_or(1, |n| n.get()));
    let embedder = Bert::load(model("bge-small-q8.gguf")?)?;
    let library = read(&args, &embedder)?;
    if library.passages.is_empty() {
        return Err("there is no text in these files".into());
    }
    eprintln!("{} documents, {} passages.", library.documents.len(), library.passages.len());
    if let Some(path) = save {
        fs::write(&path, library.save()).map_err(|e| format!("{path}: {e}"))?;
    }
    let judge = Bert::load(model("minilm-q8.gguf")?)?;
    let mut flint = Flint { library, judge, embedder, writer: Qwen::load(model("qwen3-0.6b-q8.gguf")?)? };
    if let Some(question) = question {
        return flint.ask(&question);
    }
    loop {
        eprint!("\nYour question: ");
        let mut line = String::new();
        if stdin().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            return Ok(());
        }
        if !line.trim().is_empty() {
            flint.ask(line.trim())?;
        }
    }
}

fn model(name: &str) -> flint::Result<File> {
    let path = PathBuf::from(std::env::var("FLINT_MODELS").unwrap_or("models".into())).join(name);
    File::open(&path).map_err(|e| format!("{}: {e}\nGet the models with tools/get_models.sh.", path.display()))
}

fn read(paths: &[String], embedder: &Bert) -> flint::Result<Library> {
    if let [path] = paths && path.ends_with(".flint") {
        return Library::load(&fs::read(path).map_err(|e| format!("{path}: {e}"))?);
    }
    let mut files = vec![];
    paths.iter().try_for_each(|p| collect(Path::new(p), true, &mut files))?;
    let mut library = Library::new(embedder.width);
    for file in files {
        let name = file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        // One bad file shouldn't stop the others.
        let text = fs::read(&file).map_err(|e| e.to_string()).and_then(|bytes| {
            if bytes.starts_with(b"%PDF") { pdf::text(&bytes) } else { Ok(String::from_utf8_lossy(&bytes).into_owned()) }
        });
        match text {
            Ok(text) => library.add(Document { name: name.clone(), text }, embedder, |done, all| {
                if std::io::stderr().is_terminal() {
                    eprint!("\r\x1b[KReading {name}: {done} of {all}");
                }
            }),
            Err(message) => eprintln!("\r\x1b[KSkipped {}: {message}", file.display()),
        }
    }
    if std::io::stderr().is_terminal() {
        eprint!("\r\x1b[K");
    }
    Ok(library)
}

/// Lists the files in a folder and the folders in it. Files that were named are always taken.
fn collect(path: &Path, named: bool, files: &mut Vec<PathBuf>) -> flint::Result<()> {
    if path.is_dir() {
        let entries = fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut inside: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        inside.sort();
        let hidden = |p: &PathBuf| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'));
        return inside.iter().filter(|p| !hidden(p) && !p.is_symlink()).try_for_each(|p| collect(p, false, files));
    }
    let kind = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
    if named || KINDS.contains(&kind.as_str()) {
        files.push(path.into());
    }
    Ok(())
}

impl Flint {
    fn ask(&mut self, question: &str) -> flint::Result<()> {
        let start = Instant::now();
        let hits = self.library.search(question, &self.embedder, Some(&self.judge), rag::USED, None)?;
        let searched = start.elapsed().as_secs_f64();
        let passages: Vec<(String, &str)> =
            hits.iter().map(|h| (self.library.title(h.passage as usize), self.library.text(h.passage as usize))).collect();
        let prompt = rag::prompt(&self.writer, question, &passages)?;
        let mut looks = vec![];
        println!();
        rag::answer(&self.writer, &prompt, rag::LONGEST, |_, _| (), |piece, glances| {
            let _ = stdout().write_all(piece).and_then(|_| stdout().flush());
            looks.extend(glances);
        })?;
        println!("\n");
        for (i, (title, text)) in passages.iter().enumerate() {
            println!("[{}] {title}\n{}\n", i + 1, glowing(text, looks.iter().filter(|g| g.source == i)));
        }
        eprintln!("Searched in {searched:.2} s, answered in {:.1} s.", start.elapsed().as_secs_f64());
        Ok(())
    }
}

/// Colours the words that the model looked at while it wrote. Plain text if this isn't a terminal.
fn glowing<'a>(text: &str, glances: impl Iterator<Item = &'a Glance>) -> String {
    if !stdout().is_terminal() {
        return text.into();
    }
    let mut light = vec![0f32; text.len()];
    for glance in glances {
        light[glance.range.clone()].iter_mut().for_each(|l| *l = l.max(glance.weight));
    }
    let mut out = String::new();
    let mut at = 0;
    for word in text.split_inclusive(char::is_whitespace) {
        let strongest = light[at..at + word.len()].iter().fold(0f32, |a, &b| a.max(b));
        at += word.len();
        match strongest {
            s if s > 0.25 => out += &format!("\x1b[1;38;5;208m{word}\x1b[0m"),
            s if s > 0.06 => out += &format!("\x1b[38;5;180m{word}\x1b[0m"),
            _ => out += &format!("\x1b[2m{word}\x1b[0m"),
        }
    }
    out
}
