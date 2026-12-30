# How Flint works

RAG stands for "retrieval-augmented generation": first look something up, then write. A language model only
knows what it was trained on. It has never seen your contract or your lecture notes, and if you ask about
them, it makes something up. So Flint searches your documents first, gives the model the four passages that
fit best, and lets it answer from those.

This page follows one question through the program, with the file for each step. Every step is a few hundred
lines at most, so the code can be read next to it.

```
file ─► text ─► passages ─► vectors ─► graph       (once per document)
                        └─► word lists

question ─► graph ──────┐
        └─► word lists ─┴─► merge ─► re-rank ─► 4 passages ─► language model ─► answer
```

## 1. Reading the file

**`src/pdf/`** A PDF contains no text. It contains commands like "draw shape 37 of font F2 at this place".
To get text back, Flint

1. finds the objects in the file. It scans the whole file instead of trusting the table of contents at the
   end, because that table is often broken.
2. unpacks them. `inflate.rs` is the decompressor for the format that zip and PNG use too.
3. follows the drawing commands and notes the place of every letter.
4. asks the font which letter each shape is. Fonts can carry a table for this, use one of the standard
   encodings, or give the shapes names such as `eacute`.
5. puts letters together to words, lines, columns and paragraphs by looking at the gaps. A line in larger type
   becomes a heading. Page numbers and headers that repeat are dropped, and words that were divided at the end
   of a line are joined.

## 2. Cutting it into passages

**`src/chunk.rs`** The search returns passages, not documents. A passage should be short enough to be about one
thing, and long enough to make sense alone. Paragraphs are put together up to 180 words. A longer paragraph is
cut at the end of a sentence. The document's name and the headings above are always read with the passage, because
"The fee is 40 euros" is useless without knowing which fee.

## 3. Turning text into a vector

**`src/wordpiece.rs`, `src/bert.rs`** The embedding model reads a passage and gives back 384 numbers. It was
trained so that texts with a similar meaning get similar numbers. "How much is the rent?" and "The flat costs
900 euros a month" share no word, but their vectors point in nearly the same direction.

The model is `bge-small-en-v1.5`, a BERT with 12 layers. Its trained weights are public. The program that runs
them is part of Flint.

## 4. Finding the closest vectors

**`src/hnsw.rs`** Comparing the question with every passage would work for a thousand passages, but not for ten
million. So every passage is linked to passages near it, and the search walks along the links, always to a
neighbour that is closer to the question. This is the HNSW graph of
[Malkov and Yashunin](https://arxiv.org/abs/1603.09320), which most vector databases use.

Two ideas make it work:

- **Levels.** One passage in sixteen is also on a second level, one of those in sixteen on a third, and so on.
  The links up there are long. The search starts at the top and gets near the goal in a few jumps, like taking
  the motorway before the side streets.
- **Links in different directions.** If a passage were linked only to its nearest neighbours, groups of similar
  passages would have no way out. So a link is left out if the target can be reached through a neighbour that is
  already linked. On the website this is what you see when the orange path jumps between groups.

A search keeps the 64 best candidates and stops when none of them has a closer neighbour. It can miss a passage.
How often that happens is measured in the README.

## 5. Finding the same words

**`src/bm25.rs`, `src/stem.rs`** Vectors are bad at exact things: a product number, a rare name, a paragraph of
a law. So there is a second search that only looks at words. It is BM25, the formula search engines have used
since the 1990s: rare words count more, repeating a word helps less each time, and long passages get no
advantage. Word endings are cut off first, so that "connected" finds "connection".

## 6. Putting both lists together

**`src/rag.rs`, `merge`** The points of the two searches can't be added, they mean different things. So only the
places count: a passage gets 1 / (60 + place) from each list. Being fourth in both lists beats being first in one.
This is called reciprocal rank fusion.

## 7. Reading the best ones properly

**`src/bert.rs`, `judge`** The embedding model never sees the question and the passage together. A second model
does: it reads both at once and says how well they fit. That is far more exact and far too slow for the whole
library, so it only reads the best 20.

I expected that this model should simply decide the final order. Measured, that was wrong: it helped with everyday
questions, but made the search for scientific claims worse than leaving it out. So its order is only a third list in the
merge, and counts five times as much as the others.

## 8. Writing the answer

**`src/bpe.rs`, `src/qwen.rs`** The four best passages and the question go to Qwen3, a language model with 28
layers. It gives every word piece in its vocabulary a score for coming next. Flint takes the best one, adds it to the text, and asks
again. Because it always takes the best, the same question gives the same answer.

Every new piece looks back at all pieces before it. What those carry (their "keys" and "values") is kept in
memory, so that only the new piece has to be computed. Without that, every word would take as long as reading
the whole prompt.

## 9. The glowing words

While the model writes a piece, each of its 448 attention heads (28 layers with 16 heads) spreads one unit of
attention over everything before. Most heads care about grammar or position. A few do something very useful here:
they look at exactly the word that the model is about to copy.

I found them by measuring. `check heads` gives the model training questions together with the right answer, and
notes how much of each head's attention lies on the word that comes next. The average head puts 2% there. The
best one, head 14 in layer 16, puts 62% there. Flint averages the five best heads, and those weights are the
glow on the page.

So the glow isn't a second model's guess about where an answer may come from. It is what this model looked at
for that word. It is still not a proof that the answer is right.

## 10. Making it fast

**`src/simd.rs`, `src/tensor.rs`, `src/pool.rs`** Nearly all the time goes into multiplying matrices.

- **Small numbers.** Weights are stored with 8 bits instead of 32. Each group of 32 weights has its own scale, so
  one large value doesn't spoil the others. This is a quarter of the memory, and memory is what limits the speed.
- **Special instructions.** Processors can multiply 64 small numbers and add them up in groups of four with one
  instruction. There are versions for Intel and AMD (AVX2 and AVX-512), ARM, which is in every Mac and phone, and browsers. A test
  compares each one with a plain loop.
- **Tiles.** My first version multiplied row by row, and spent much of the time adding up each row at the end. Now
  the weights are rearranged so that one instruction works on 16 rows, and nothing has to be added up
  afterwards. This made embedding four times faster.
- **Several cores.** A small thread pool shares out the rows. In the browser the threads are web workers that share one memory.

## 11. Inside the browser

**`src/wasm.rs`, `web/`** The same Rust code is compiled to WebAssembly. Browsers only allow threads to share
memory if the server sends two special headers, and GitHub Pages can't send them. So a service worker, a small
script between the page and the network, adds them. The models are kept in the browser's storage, so the page also
works offline from the second visit on.

The map is drawn with WebGL. Each passage pulls the passages closest to it and pushes others away, until topics
stand apart (`src/layout.rs`).
