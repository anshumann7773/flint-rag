//! What the website can call. The page sends bytes into the memory of this program and gets events
//! back through `host_event`. `web/worker.js` is the other side.

use crate::bert::Bert;
use crate::gguf::Source;
use crate::hnsw::MeaningIndex;
use crate::json::quote;
use crate::qwen::Qwen;
use crate::rag::{self, Document, Hit, Library};
use crate::{Result, layout, pdf, pool};
use std::sync::Mutex;

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    /// Copies a part of the model file that the page has downloaded into this memory.
    fn host_read(start: f64, to: *mut u8, len: usize);
    fn host_event(kind: u32, from: *const u8, len: usize);
    fn host_milliseconds() -> f64;
}

/// Must be the same numbers as in web/worker.js.
#[repr(u32)]
enum Event {
    Error = 0,
    Progress = 1,
    Library = 2,
    Places = 3,
    Found = 4,
    Piece = 5,
    File = 6,
    Prompt = 7,
}

struct State {
    embedder: Option<Bert>,
    judge: Option<Bert>,
    writer: Option<Qwen>,
    library: Option<Library>,
    /// The last question with what was found for it.
    question: String,
    hits: Vec<Hit>,
}

static STATE: Mutex<State> =
    Mutex::new(State { embedder: None, judge: None, writer: None, library: None, question: String::new(), hits: vec![] });

fn tell(event: Event, bytes: &[u8]) {
    unsafe { host_event(event as u32, bytes.as_ptr(), bytes.len()) }
}

fn progress(done: usize, total: usize) {
    tell(Event::Progress, format!("[{done},{total}]").as_bytes());
}

struct Download(u64);

impl Source for Download {
    fn size(&self) -> u64 {
        self.0
    }

    fn read(&mut self, start: u64, out: &mut [u8]) -> Result<()> {
        if start.saturating_add(out.len() as u64) > self.0 {
            return Err("the model file is cut off".into());
        }
        unsafe { host_read(start as f64, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn reserve(len: usize) -> *mut u8 {
    Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr()
}

/// The next web worker that calls `help` belongs to the team from now on.
#[unsafe(no_mangle)]
pub extern "C" fn join() {
    pool::join();
}

#[unsafe(no_mangle)]
pub extern "C" fn help() {
    pool::help();
}

/// Takes over the bytes from `reserve`.
unsafe fn received(from: *mut u8, len: usize) -> Vec<u8> {
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(from, len)) }.into_vec()
}

fn run(action: impl FnOnce(&mut State) -> Result<()>) {
    if let Err(message) = action(&mut STATE.lock().unwrap()) {
        tell(Event::Error, message.as_bytes());
    }
}

/// Loads a model that the page has downloaded: 0 the embedding model, 1 the judge, 2 the writer.
#[unsafe(no_mangle)]
pub extern "C" fn load_model(which: u32, size: f64) {
    run(|state| {
        let file = Download(size as u64);
        match which {
            0 => state.embedder = Some(Bert::load(file)?),
            1 => state.judge = Some(Bert::load(file)?),
            _ => state.writer = Some(Qwen::load(file)?),
        }
        Ok(())
    });
}

/// Opens a library file, or starts an empty one if there are no bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn open_library(from: *mut u8, len: usize) {
    let bytes = unsafe { received(from, len) };
    run(|state| {
        state.library = Some(if bytes.is_empty() { Library::new(384) } else { Library::load(&bytes)? });
        describe(state)
    });
}

/// Adds a document. The bytes are its name, a zero, and then a PDF file or plain text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn add_document(from: *mut u8, len: usize) {
    let bytes = unsafe { received(from, len) };
    run(|state| {
        let zero = bytes.iter().position(|&b| b == 0).ok_or("a document needs a name")?;
        let (name, content) = (String::from_utf8_lossy(&bytes[..zero]), &bytes[zero + 1..]);
        let text = if content.starts_with(b"%PDF") { pdf::text(content)? } else { String::from_utf8_lossy(content).into_owned() };
        if text.trim().is_empty() {
            return Err("there is no text in this file".into());
        }
        let embedder = state.embedder.as_ref().ok_or("the embedding model is not loaded")?;
        let library = state.library.get_or_insert_with(|| Library::new(embedder.width));
        library.add(Document { name: name.into(), text }, embedder, progress);
        describe(state)
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn save_library() {
    run(|state| {
        tell(Event::File, &state.library.as_ref().ok_or("there is no library")?.save());
        Ok(())
    });
}

/// Tells the page what is in the library, and where to draw it.
fn describe(state: &State) -> Result<()> {
    let library = state.library.as_ref().ok_or("there is no library")?;
    let names: Vec<String> = library.documents.iter().map(|d| quote(&d.name)).collect();
    let owners: Vec<String> = library.passages.iter().map(|p| p.0.to_string()).collect();
    let beginnings: Vec<String> = (0..library.passages.len()).map(|p| quote(&library.text(p).chars().take(110).collect::<String>())).collect();
    let links = links(&library.meanings);
    let levels: Vec<usize> = (0..library.meanings.levels()).map(|l| library.meanings.on_level(l)).collect();
    let text = format!("{{\"documents\":[{}],\"owners\":[{}],\"beginnings\":[{}],\"links\":{links:?},\"levels\":{levels:?}}}", names.join(","), owners.join(","), beginnings.join(","));
    tell(Event::Library, text.as_bytes());
    let places = layout::places(&library.meanings);
    let bytes: Vec<u8> = places.as_flattened().iter().flat_map(|v| v.to_le_bytes()).collect();
    tell(Event::Places, &bytes);
    Ok(())
}

/// The three closest links of every passage, enough for the picture.
fn links(index: &MeaningIndex) -> Vec<u32> {
    (0..index.len() as u32).flat_map(|p| index.neighbours(0, p).iter().take(3).flat_map(move |&o| [p, o])).collect()
}

/// Searches the library. `use_judge` is 0 to leave the re-ranking out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn search(from: *mut u8, len: usize, use_judge: u32) {
    let bytes = unsafe { received(from, len) };
    run(|state| {
        state.question = String::from_utf8_lossy(&bytes).into_owned();
        let embedder = state.embedder.as_ref().ok_or("the embedding model is not loaded")?;
        let library = state.library.as_mut().ok_or("there is no library")?;
        let judge = if use_judge == 1 { state.judge.as_ref() } else { None };
        let mut steps = vec![];
        let start = unsafe { host_milliseconds() };
        state.hits = library.search(&state.question, embedder, judge, rag::USED, Some(&mut steps))?;
        let time = unsafe { host_milliseconds() } - start;
        let hits: Vec<String> = state.hits.iter().map(|hit| describe_hit(library, hit)).collect();
        let steps: Vec<String> = steps.iter().map(|(level, from, to)| format!("{level},{from},{to}")).collect();
        tell(Event::Found, format!("{{\"hits\":[{}],\"steps\":[{}],\"compared\":{},\"time\":{time:.1}}}", hits.join(","), steps.join(","), library.compared()).as_bytes());
        Ok(())
    });
}

fn describe_hit(library: &Library, hit: &Hit) -> String {
    let number = |n: Option<usize>| n.map_or("null".into(), |n| (n + 1).to_string());
    format!(
        "{{\"passage\":{},\"title\":{},\"text\":{},\"words\":{},\"meaning\":{},\"judged\":{}}}",
        hit.passage,
        quote(&library.title(hit.passage as usize)),
        quote(library.text(hit.passage as usize)),
        number(hit.by_words),
        number(hit.by_meaning),
        hit.judged.map_or("null".into(), |j| format!("{j:.2}")),
    )
}

/// Writes the answer to the last question.
#[unsafe(no_mangle)]
pub extern "C" fn answer() {
    run(|state| {
        let writer = state.writer.as_ref().ok_or("the language model is not loaded")?;
        let library = state.library.as_ref().ok_or("there is no library")?;
        let passages: Vec<(String, &str)> =
            state.hits.iter().map(|h| (library.title(h.passage as usize), library.text(h.passage as usize))).collect();
        let prompt = rag::prompt(writer, &state.question, &passages)?;
        tell(Event::Prompt, prompt.tokens.len().to_string().as_bytes());
        rag::answer(writer, &prompt, rag::LONGEST, progress, |piece, glances| {
            // JavaScript counts letters differently, so the places are translated.
            let looks: Vec<String> = glances.iter().map(|g| {
                let text = passages[g.source].1;
                let place = |byte: usize| text[..text.floor_char_boundary(byte)].encode_utf16().count();
                format!("[{},{},{},{:.3}]", g.source, place(g.range.start), place(g.range.end), g.weight)
            }).collect();
            tell(Event::Piece, format!("{{\"bytes\":{piece:?},\"looks\":[{}]}}", looks.join(",")).as_bytes());
        })
    });
}
