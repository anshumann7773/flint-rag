//! Runs single parts of Flint on many inputs, so that the scripts in checks/ can compare them with
//! the well-known libraries. Texts come in as JSON lists, results go out as JSON or raw numbers.

use flint::hnsw::{MeaningIndex, Seen};
use flint::json::{Json, quote};
use flint::rag::{self, Document, Library};
use flint::{bert::Bert, bm25::WordIndex, convert, pool, qwen::Qwen, stem::stem};
use std::fs::{self, File};
use std::time::Instant;

fn main() -> flint::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let cores = std::env::var("CORES").ok().and_then(|c| c.parse().ok());
    pool::start(cores.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())));
    match args[..] {
        ["convert", folder, out] => {
            let read = |name: &str| fs::read(format!("{folder}/{name}")).map_err(|e| format!("{name}: {e}"));
            let text = |name: &str| read(name).map(|b| String::from_utf8_lossy(&b).into_owned());
            write(out, &convert::bert(&read("model.safetensors")?, &text("config.json")?, &text("vocab.txt")?)?)
        }
        ["split", model, texts, out] => {
            let texts = strings(texts)?;
            let lists: Vec<Vec<u32>> = match Bert::load(open(model)?) {
                Ok(bert) => pool::map(texts.len(), |i| bert.tokenizer.split(&texts[i])),
                Err(_) => {
                    let qwen = Qwen::load(open(model)?)?;
                    pool::map(texts.len(), |i| qwen.tokenizer.encode(&texts[i]))
                }
            };
            write(out, format!("{lists:?}").as_bytes())
        }
        ["stem", words, out] => {
            let stems: Vec<String> = strings(words)?.iter().map(|w| quote(&stem(w))).collect();
            write(out, format!("[{}]", stems.join(",")).as_bytes())
        }
        ["embed", model, texts, out] | ["embed-questions", model, texts, out] => {
            let (bert, texts) = (Bert::load(open(model)?)?, strings(texts)?);
            let start = Instant::now();
            let question = args[0] == "embed-questions";
            let vectors = pool::map(texts.len(), |i| if question { bert.embed_question(&texts[i]) } else { bert.embed(&texts[i]) });
            println!("{:.3}", start.elapsed().as_secs_f64());
            write_floats(out, &vectors.concat())
        }
        ["judge", model, pairs, out] => {
            let (bert, pairs) = (Bert::load(open(model)?)?, strings(pairs)?);
            let start = Instant::now();
            let scores = pool::map(pairs.len() / 2, |i| bert.judge(&pairs[2 * i], &pairs[2 * i + 1]));
            println!("{:.3}", start.elapsed().as_secs_f64());
            write_floats(out, &scores.into_iter().collect::<flint::Result<Vec<f32>>>()?)
        }
        ["words", passages, questions, count, out] => {
            let (passages, questions, count) = (strings(passages)?, strings(questions)?, whole(count)?);
            let start = Instant::now();
            let mut index = WordIndex::default();
            passages.iter().for_each(|p| index.add(p));
            let built = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let found: Vec<_> = questions.iter().map(|q| index.search(q, count)).collect();
            println!("{built:.3} {:.6}", start.elapsed().as_secs_f64() / questions.len() as f64);
            write_found(out, &found)
        }
        // Builds the graph once and searches with several efforts. Prints seconds for the building,
        // then effort and questions per second for each.
        ["graph", vectors, questions, width, count, efforts, out] => {
            let (width, count) = (whole(width)?, whole(count)?);
            let (vectors, questions) = (floats(vectors)?, floats(questions)?);
            let start = Instant::now();
            let (mut index, mut seen) = (MeaningIndex::new(width, 200), Seen::default());
            vectors.chunks_exact(width).for_each(|v| index.add(v, &mut seen));
            println!("{:.3}", start.elapsed().as_secs_f64());
            for effort in efforts.split(',') {
                let start = Instant::now();
                let search = |q: &[f32], seen: &mut Seen| match whole(effort) {
                    Ok(0) | Err(_) => index.search_all(q, count),
                    Ok(effort) => index.search(q, count, effort, seen, None),
                };
                let found: Vec<_> = questions.chunks_exact(width).map(|q| search(q, &mut seen)).collect();
                println!("{effort} {:.1}", found.len() as f64 / start.elapsed().as_secs_f64());
                write_found(&format!("{out}.{effort}"), &found)?;
            }
            Ok(())
        }
        // Scores of the language model for the token after each text, which is given as token numbers.
        ["next", model, tokens, out] => {
            let qwen = Qwen::load(open(model)?)?;
            let lists = Json::parse(&text(tokens)?)?;
            let mut all = vec![];
            for list in lists.list().ok_or("not a list")? {
                let tokens: Vec<u32> = list.list().unwrap_or(&[]).iter().filter_map(|n| n.number().map(|n| n as u32)).collect();
                all.extend(qwen.read(&tokens, &mut qwen.memory(), None));
            }
            write_floats(out, &all)
        }
        // Finds the heads that look at the word which comes next. The input is a list of
        // [question, passages, number of the right passage, answer, where the answer starts in it].
        ["heads", model, examples, out] => heads(&Qwen::load(open(model)?)?, &Json::parse(&text(examples)?)?, out),
        // Builds a library from a list of names and texts, in turn.
        ["library", embedder, documents, out] => {
            let embedder = Bert::load(open(embedder)?)?;
            let mut library = Library::new(embedder.width);
            for pair in strings(documents)?.as_chunks::<2>().0 {
                library.add(Document { name: pair[0].clone(), text: pair[1].clone() }, &embedder, |_, _| ());
            }
            write(out, &library.save())
        }
        // Answers questions from a library. Writes for each: the passages found, their first and last
        // byte, the answer, and for every piece of the answer where the model looked most.
        ["ask", library, embedder, judge, model, questions, count, out] => {
            let mut library = Library::load(&fs::read(library).map_err(|e| e.to_string())?)?;
            let (embedder, judge) = (Bert::load(open(embedder)?)?, Bert::load(open(judge)?)?);
            let qwen = if model == "none" { None } else { Some(Qwen::load(open(model)?)?) };
            let mut lines = vec![];
            for question in strings(questions)? {
                lines.push(ask(&mut library, &embedder, &judge, qwen.as_ref(), &question, whole(count)?)?);
                write(out, format!("[{}]", lines.join(",\n")).as_bytes())?;
            }
            Ok(())
        }
        ["pdf", file, out] => write(out, flint::pdf::text(&fs::read(file).map_err(|e| e.to_string())?)?.as_bytes()),
        ["speed", model] => {
            let qwen = Qwen::load(open(model)?)?;
            let mut memory = qwen.memory();
            let start = Instant::now();
            (0..8).for_each(|_| drop(qwen.read(&[1000; 64], &mut memory, None)));
            let reading = 512.0 / start.elapsed().as_secs_f64();
            let start = Instant::now();
            (0..64).for_each(|_| drop(qwen.read(&[1000], &mut memory, None)));
            println!("{reading:.1} {:.1}", 64.0 / start.elapsed().as_secs_f64());
            Ok(())
        }
        _ => Err("see src/bin/check.rs for what this can do".into()),
    }
}

fn ask(library: &mut Library, embedder: &Bert, judge: &Bert, model: Option<&Qwen>, question: &str, count: usize) -> flint::Result<String> {
    let hits = library.search(question, embedder, Some(judge), count, None)?;
    let found: Vec<String> = hits.iter().map(|h| {
        let (document, passage) = &library.passages[h.passage as usize];
        format!("[{document},{},{},{}]", passage.range.start, passage.range.end, h.judged.unwrap_or(0.0))
    }).collect();
    let (mut answer, mut looks) = (vec![], vec![]);
    if let Some(model) = model {
        let passages: Vec<_> = hits.iter().map(|h| (library.title(h.passage as usize), library.text(h.passage as usize))).collect();
        let prompt = rag::prompt(model, question, &passages)?;
        rag::answer(model, &prompt, 80, |_, _| (), |piece, glances| {
            answer.extend(piece);
            let best = glances.iter().max_by(|a, b| a.weight.total_cmp(&b.weight));
            let best = best.map_or("null".into(), |g| format!("[{},{},{},{}]", g.source, g.range.start, g.range.end, g.weight));
            looks.push(format!("[{},{best}]", quote(&String::from_utf8_lossy(piece))));
        })?;
    }
    let answer = quote(&String::from_utf8_lossy(&answer));
    Ok(format!("{{\"passages\":[{}],\"answer\":{answer},\"looks\":[{}]}}", found.join(","), looks.join(",")))
}

fn heads(model: &Qwen, examples: &Json, out: &str) -> flint::Result<()> {
    let mut sums = vec![0f32; model.layers() * model.heads];
    let mut count = 0;
    for example in examples.list().ok_or("not a list")? {
        let part = |i: usize| example.list().and_then(|l| l.get(i)).ok_or("an example is incomplete");
        let text = |i: usize| part(i).map(|p| p.text().unwrap_or(""));
        let number = |i: usize| part(i).map(|p| p.number().unwrap_or(0.0) as usize);
        let passages: Vec<_> = part(1)?.list().unwrap_or(&[]).iter().map(|p| ("Passage".to_string(), p.text().unwrap_or(""))).collect();
        let prompt = rag::prompt(model, text(0)?, &passages)?;
        let (right, mut at) = (number(2)?, number(4)?);
        let (mut memory, mut looks) = (model.memory(), vec![]);
        model.read(&prompt.tokens, &mut memory, Some(&mut looks));
        for token in model.tokenizer.encode(text(3)?) {
            let end = at + model.tokenizer.bytes(token).len();
            for (sum, look) in sums.iter_mut().zip(&looks) {
                for (origin, weight) in prompt.origins.iter().zip(look) {
                    if origin.as_ref().is_some_and(|(s, r)| *s == right && r.start < end && at < r.end) {
                        *sum += weight;
                    }
                }
            }
            (at, count) = (end, count + 1);
            looks.clear();
            model.read(&[token], &mut memory, Some(&mut looks));
        }
    }
    write_floats(out, &sums.iter().map(|s| s / count as f32).collect::<Vec<_>>())
}

fn open(path: &str) -> flint::Result<File> {
    File::open(path).map_err(|e| format!("{path}: {e}"))
}

fn text(path: &str) -> flint::Result<String> {
    fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn whole(text: &str) -> flint::Result<usize> {
    text.parse().map_err(|_| format!("{text} is not a whole number"))
}

fn strings(path: &str) -> flint::Result<Vec<String>> {
    let json = Json::parse(&text(path)?)?;
    json.list().and_then(|l| l.iter().map(|t| t.text().map(String::from)).collect()).ok_or(format!("{path} is not a list of texts"))
}

fn floats(path: &str) -> flint::Result<Vec<f32>> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn write(path: &str, bytes: &[u8]) -> flint::Result<()> {
    fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
}

fn write_floats(path: &str, values: &[f32]) -> flint::Result<()> {
    write(path, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}

fn write_found(path: &str, found: &[Vec<(u32, f32)>]) -> flint::Result<()> {
    let lists: Vec<String> = found.iter().map(|list| {
        let pairs: Vec<String> = list.iter().map(|(p, s)| format!("[{p},{s}]")).collect();
        format!("[{}]", pairs.join(","))
    }).collect();
    write(path, format!("[{}]", lists.join(",")).as_bytes())
}
