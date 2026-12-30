# Flint

**Ask your own documents, inside one browser tab. Every part is built from scratch, and the list of dependencies is empty.**

[**Try it in your browser**](https://anshumann7773.github.io/flint-rag/) · [How it works](docs/how-it-works.md)

![Flint answering a question. The words of the source that the model looked at are glowing.](docs/answer.png)

You drop in a PDF and ask a question. Flint finds the passages that fit, a language model writes the answer from
them, and the words it looked at while writing light up. All of it happens on your own computer. There is no server, so
your files can't leave the tab.

This is called RAG, retrieval-augmented generation: look something up first, then answer. It is how most companies connect
a language model to their own documents. The usual way to build it is to connect about ten libraries. I wanted to
know what is inside them, so this project builds those parts itself:

```toml
# Yes, this is empty. That is the point of the project.
[dependencies]
```

| Written here | Usually comes from | Lines | How I know it works |
|---|---|--:|---|
| Cutting text into word pieces | tokenizers | 212 | the same pieces as Hugging Face for 66,456 (BERT) and 66,455 (Qwen3) of 66,461 texts |
| The two search models | PyTorch, sentence-transformers | 160 | vectors agree with PyTorch's: cosine 0.9999 on average |
| The language model | llama.cpp, Ollama | 174 | the same next word as PyTorch in 23 of 24 texts, and the last one is nearly a tie |
| Fast arithmetic on several cores | ggml, OpenBLAS | 545 | every processor version is tested against a plain loop |
| Reading model files | safetensors, gguf | 549 | opens the published files, survives damaged ones |
| The graph for searching by meaning | hnswlib, FAISS, a vector database | 227 | as exact as hnswlib at the same settings, and as fast |
| The index for searching by words | rank-bm25, Elasticsearch | 180 | word endings cut like PyStemmer's for 89,120 of 89,127 words |
| Reading PDF files | pypdf, pdfminer | 901 | on 28 papers and laws, agrees with both libraries nearly as well as they agree with each other |
| Cutting documents, ranking, asking | LangChain, LlamaIndex | 410 | measured below |

3,562 lines of Rust, without tests. In the browser it is one file of 446 KB. Only the trained weights of the three models come from
others: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) for searching,
[ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) for ranking and [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) for writing.

## Does it work as well as the real ones?

**Finding the right passage.** Public test sets from [BEIR](https://github.com/beir-cellar/beir), with questions Flint wasn't
tuned on. The score is nDCG@10: 1 means that all the right passages come first.

| | SciFact (300 scientific claims, 5,183 passages) | NFCorpus (323 health questions, 3,633 passages) | FiQA (648 money questions, 57,638 passages) |
|---|--:|--:|--:|
| Words only | 0.677 | 0.321 | 0.236 |
| *the same with the library bm25s* | *0.671* | *0.318* | *0.236* |
| Meaning only | 0.712 | 0.343 | **0.402** |
| *the published score of the same model* | *0.713* | *0.343* | *0.403* |
| Both together | **0.732** | 0.363 | 0.362 |
| Both, then re-ranked | 0.723 | **0.365** | 0.381 |

Two results surprised me. Combining both searches isn't always better: in FiQA, questions and answers come from forums and share few
words, so the word search only gets in the way. And re-ranking doesn't help everywhere. I kept it because people mostly ask for facts, and there it does: on 100 such questions
used for tuning, the right passage came first 90 times instead of 79.

**Searching the graph.** 57,638 passages, the same vectors and settings, one processor core:

| Candidates kept | Flint finds | hnswlib finds | Flint, questions per second | hnswlib, questions per second |
|--:|--:|--:|--:|--:|
| 20 | 86.2% | 86.6% | 17,422 | 14,656 |
| 64 (used by Flint) | 96.2% | 96.1% | 6,925 | 6,547 |
| 200 | 99.3% | 99.2% | 2,633 | 2,403 |

"Finds" is the share of the ten closest passages. Building the graph takes 19.7 seconds, and 20.3 with hnswlib.

**Whole answers.** 200 questions that people wrote about 35 Wikipedia articles, and 100 trick questions which the articles
can't answer ([SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)). An answer counts as right only if it contains an
accepted answer word for word.

| | right | "I can't find this" | wrong |
|---|--:|--:|--:|
| Qwen3 0.6B alone | 13 of 200 | 0 | 187 |
| **The same model with Flint** | **114 of 200** | 30 | 56 |
| With Flint, trick questions | | 40 of 100 | 60 |

The right passage was among the four that the model reads for 187 of the 200 questions. So most of the mistakes happen while
reading, not while searching. A larger model (Qwen3 1.7B) declined 31 of 50 trick questions where this one declined about 20, but it needs a
download of 1 GB and three times as long, which is too much for a web page.

**The glowing words.** For 188 of the 217 word pieces that make up right answers (87%), the brightest spot in the sources was on the
answer itself.

![The measurements as shown on the website.](docs/numbers.png)

## What you see

![The map of a library: every shard is a passage, and an orange path shows the search walking through it.](docs/search.png)

- **The map** has one shard for each passage. Shards that are close together are about similar things. When you
  ask, you see the real path the search took through the graph, not an animation made up for it.
- **The glow** shows where the model looked for each word. A few of its attention heads look at exactly the word they
  are about to copy, and I found those by measuring all 448. Point at a word of the answer to see its source.
- **The example questions** play a recorded run, so nobody has to download a model first. The page says so.
  Your own questions run live.

<img src="docs/phone.png" width="260" alt="Flint on a phone">

## Run it yourself

You need [Rust](https://rustup.rs). There is nothing else to install.

```bash
git clone https://github.com/anshumann7773/flint-rag && cd flint-rag
./tools/get_models.sh
cargo run --release -- contract.pdf notes/ "When does the contract end?"
```

Leave out the question to ask several. Add `--save my.flint` to keep the library, and open it later with `flint my.flint`.

The website: `./tools/build_web.sh` (needs the nightly compiler with `rust-src` and the `wasm32-unknown-unknown` target), then
`python3 -m http.server -d web`.

## Repeat the measurements

```bash
cargo test                          # every part, and every kind of fast arithmetic against a plain loop
pip install -r checks/requirements.txt
python checks/split.py              # word pieces and stemming, against tokenizers and PyStemmer
python checks/models.py             # the three models, against PyTorch
python checks/pdf.py <folder>       # reading PDFs, against pypdf and pdfminer
python checks/search.py             # finding passages, on three public test sets
python checks/graph.py              # the search graph, against hnswlib
python checks/answers.py test       # whole answers, on SQuAD 2.0
```

Settings were chosen on other questions than the ones reported here (`checks/search.py tune`, `checks/answers.py tune`).

## What it can't do

- **The writer is small.** Qwen3 0.6B fits into a browser, but it finds facts better than it explains. Answers to "why"
  questions can be wrong even when the right passage is there. That is why the passages always stand below the answer.
- **It can miss that there is no answer.** Flint declines when the model shows doubt, and still answers 60% of the trick
  questions in the test.
- **English only.** The search models were trained on English text.
- **No scans.** A PDF needs real text in it. Flint doesn't read pictures, and tables lose their columns.
- **It is not the fastest engine.** On the same four cores llama.cpp reads 1.7 times as fast (651 against 392 tokens a
  second) and writes 1.5 times as fast (72 against 49).

## Where to look first

| | |
|---|---|
| [`src/hnsw.rs`](src/hnsw.rs) | the search graph |
| [`src/simd.rs`](src/simd.rs) | the arithmetic for Intel, AMD, ARM and browsers |
| [`src/qwen.rs`](src/qwen.rs) | a language model in about 200 lines |
| [`src/pdf/`](src/pdf) | getting text out of a PDF |
| [`src/rag.rs`](src/rag.rs) | how the parts work together |

Built with help from AI tools.

MIT licence. The example library is made of Wikipedia articles from SQuAD 2.0 (CC BY-SA 4.0). The typefaces are Archivo and Newsreader (SIL Open Font License).
