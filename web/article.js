// The part of the page below the map: what was written, how well it works, and what it can't do.
// All numbers come from results.json, which tools/web_results.py makes from the measurements.

const make = (tag, text = '', name = '') => Object.assign(document.createElement(tag), { textContent: text, className: name })
const count = n => n.toLocaleString('en')
const percent = n => `${Math.round(n * 100)}%`

const PARTS = [
  ['Cutting text into word pieces', 'tokenizers', 'split', 'The same pieces as Hugging Face on 66,454 (BERT) and 66,455 (Qwen3) of 66,461 texts. The rest are rare Unicode characters.'],
  ['The two search models', 'PyTorch, sentence-transformers', 'search models', 'The vectors point the same way as PyTorch’s: cosine 0.9999 on average.'],
  ['The language model', 'llama.cpp, Ollama', 'writer', 'Picks the same next word as PyTorch in 24 of 24 texts.'],
  ['Fast arithmetic on several cores', 'ggml, OpenBLAS', 'arithmetic', 'Every processor version gives the same results as the simple loop.'],
  ['Reading model files', 'safetensors, gguf', 'files', 'Opens the files that others publish, and survives damaged ones.'],
  ['The graph for searching by meaning', 'hnswlib, FAISS, a vector database', 'graph', 'As exact as hnswlib at the same settings, and as fast. See below.'],
  ['The index for searching by words', 'rank-bm25, Elasticsearch', 'words', 'The word endings are cut like PyStemmer’s in 89,120 of 89,127 words.'],
  ['Reading PDF files', 'pypdf, pdfminer', 'pdf', 'On 28 papers and laws it agrees with the two libraries nearly as well as they agree with each other.'],
  ['Cutting documents, ranking, asking', 'LangChain, LlamaIndex', 'pipeline', 'Measured on public question sets. See below.'],
]

const LIMITS = [
  ['The writer is small.', 'Qwen3 0.6B fits into a browser, but it finds facts better than it explains. Answers to “why” questions can be wrong even when the right passage is there. That is why the passages always stand below the answer.'],
  ['It can miss that there is no answer.', 'Flint declines when the model shows doubt, and still answers 60% of the trick questions in the test.'],
  ['English only.', 'The search models were trained on English text.'],
  ['No scans.', 'A PDF needs real text in it. Flint doesn’t read pictures, and tables lose their columns.'],
  ['It is not the fastest engine.', 'On the same processor llama.cpp reads 1.7 times and writes 1.5 times as fast.'],
]

function table(lines) {
  const head = make('tr')
  for (const [text, name] of [['Part'], ['Usually comes from'], ['Lines', 'number'], ['How I know it works']]) head.append(make('th', text, name))
  const body = make('tbody')
  for (const [part, instead, key, proof] of PARTS) {
    const row = make('tr')
    row.append(make('th', part), make('td', instead, 'instead'), make('td', count(lines[key]), 'number'), make('td', proof))
    body.append(row)
  }
  const top = make('thead')
  top.append(head)
  return [top, body]
}

const COLLECTIONS = {
  scifact: ['Scientific claims', 'Which study speaks for or against this claim?', 0.71275],
  nfcorpus: ['Health questions', 'Which studies are about this food or illness?', 0.34305],
  fiqa: ['Money questions', 'Which forum answer fits?', 0.40343],
}

/** Bars for Flint, and a line across each bar where the library or the published result is. */
function searchChart(search) {
  const box = chart('Finding the right passage', 'Public test sets with questions that Flint was not tuned on. The score (nDCG@10) is 1 when all the right passages come first.')
  box.append(legend([['bar', 'Flint'], ['tick', 'the known library, or the published score of the same model']]))
  const grid = box.appendChild(make('div', '', 'panels'))
  for (const [name, [title, question, published]] of Object.entries(COLLECTIONS)) {
    if (!search[name]) continue
    const { passages, questions, 'ndcg@10': s } = search[name]
    const panel = grid.appendChild(make('div', '', 'panel'))
    panel.append(make('h4', title), make('p', `“${question}” ${count(questions)} questions, ${count(passages)} passages.`))
    const bars = [
      ['Words', s.words, s['words, bm25s'], 'bm25s'],
      ['Meaning', s.meaning, published, 'published'],
      ['Both together', s.both],
      ['Both, then re-ranked', s['all three']],
    ]
    for (const [label, value, other, who] of bars) panel.append(bar(label, value, other, who))
  }
  box.append(make('p', 'Combining both searches isn’t always better. The money questions come from forums, where questions and answers share few words, so there the word search only gets in the way.', 'after'))
  return box
}

function bar(label, value, other, who) {
  const row = make('div', '', 'row'), track = make('div', '', 'track'), fill = make('i')
  fill.style.width = percent(value)
  track.append(fill)
  if (other) {
    const tick = make('u')
    tick.style.left = `${other * 100}%`
    track.append(tick)
  }
  row.append(make('span', label), track, make('b', value.toFixed(3)))
  row.title = other ? `${label}: Flint ${value.toFixed(3)}, ${who} ${other.toFixed(3)}` : `${label}: ${value.toFixed(3)}`
  return row
}

/** Exactness against speed, one line for each program. */
function graphChart(graph) {
  const box = chart('Searching the graph', `Comparing a question with all ${count(graph.passages)} passages is exact but slow. A graph finds nearly the same ones by looking at a few. Both programs had the same vectors and settings, and one processor core.`)
  const W = innerWidth < 600 ? 360 : 720, H = 340, left = 56, right = 24, top = 34, bottom = 48
  const rows = graph['effort, recall, speed']
  const all = Object.values(rows).flat()
  const low = Math.floor(Math.min(...all.map(r => r[1])) * 10) / 10
  const [slow, fast] = [Math.min(...all.map(r => r[2])), Math.max(...all.map(r => r[2]))].map(Math.log10)
  const x = r => left + (r - low) / (1 - low) * (W - left - right)
  const y = s => top + (1 - (Math.log10(s) - slow) / (fast - slow)) * (H - top - bottom)
  const draw = (tag, attributes, text) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag)
    for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v)
    if (text) node.textContent = text
    return node
  }
  const svg = draw('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Questions per second against the share of the closest passages found, for Flint and hnswlib' })
  for (let r = low; r < 1.001; r += low < 0.75 ? 0.1 : 0.05) svg.append(draw('text', { x: x(r), y: H - bottom + 24, 'text-anchor': 'middle' }, percent(r)))
  svg.append(draw('text', { x: (left + W - right) / 2, y: H - 4, 'text-anchor': 'middle' }, 'share of the 10 closest passages that were found'))
  for (const s of [500, 1000, 2000, 5000, 10000, 20000, 50000]) {
    if (Math.log10(s) < slow || Math.log10(s) > fast) continue
    svg.append(draw('line', { x1: left, x2: W - right, y1: y(s), y2: y(s), class: 'grid' }), draw('text', { x: left - 10, y: y(s) + 5, 'text-anchor': 'end' }, count(s)))
  }
  svg.append(draw('text', { x: 0, y: 12 }, 'questions per second'))
  for (const who of ['hnswlib', 'flint']) {
    const points = rows[who].map(r => [x(r[1]), y(r[2])])
    svg.append(draw('polyline', { points: points.join(' '), class: `line ${who}` }))
    for (const [i, [px, py]] of points.entries()) {
      const [effort, recall, speed] = rows[who][i]
      const dot = draw('circle', { cx: px, cy: py, r: 4.5, class: `dot ${who}` }), target = draw('circle', { cx: px, cy: py, r: 14, fill: 'transparent' })
      target.append(draw('title', {}, `${who === 'flint' ? 'Flint' : who}, effort ${effort}: ${(recall * 100).toFixed(1)}% found, ${count(Math.round(speed))} questions per second`))
      svg.append(dot, target)
    }
  }
  box.append(legend([['line flint', 'Flint'], ['line hnswlib', 'hnswlib']]), svg)
  return box
}

/** Whole answers: right, "I can't find this", wrong. */
function answerChart(answers) {
  const box = chart('Whole answers', `${answers.answerable} questions that people wrote about Wikipedia articles, and ${answers.tricks} trick questions that the articles can’t answer. An answer counts as right if it contains one of the accepted answers, word for word. The right passage was among the four that the model reads for ${answers['right passage among the four']} of ${answers.answerable} questions.`)
  box.append(legend([['part right', 'right'], ['part unsure', 'says it can’t find it'], ['part wrong', 'wrong']]))
  for (const { label, right, unsure, wrong } of answers.rows) {
    const total = right + unsure + wrong, row = make('div', '', 'row whole'), track = make('div', '', 'stack')
    for (const [name, value] of [['right', right], ['unsure', unsure], ['wrong', wrong]]) {
      if (!value) continue
      const part = make('i', value / total > 0.05 ? String(value) : '', name)
      part.style.flexGrow = value
      part.title = `${label}: ${value} of ${total} ${name === 'unsure' ? 'not found' : name}`
      track.append(part)
    }
    row.append(make('span', label), track)
    box.append(row)
  }
  const [lit, all] = answers['light on the answer']
  box.append(make('p', `The glow was checked too. For ${percent(lit / all)} of the word pieces that make up a right answer, the brightest spot in the sources was on the answer itself.`, 'after'))
  return box
}

function chart(title, text) {
  const box = make('div', '', 'chart')
  box.append(make('h3', title), make('p', text))
  return box
}

function legend(entries) {
  const list = make('p', '', 'key')
  for (const [name, text] of entries) list.append(make('i', '', name), make('span', text))
  return list
}

export async function fillArticle() {
  const results = await (await fetch('results.json')).json()
  document.getElementById('lines').textContent = count(results.engine)
  document.getElementById('kilobytes').textContent = results.kilobytes
  document.getElementById('table').append(...table(results.lines))
  for (const [name, text] of LIMITS) {
    const line = make('p', ` ${text}`)
    line.prepend(make('b', name))
    document.getElementById('limits').append(line)
  }
  const charts = document.getElementById('charts')
  if (results.search) charts.append(searchChart(results.search))
  if (results['graph-fiqa']) charts.append(graphChart(results['graph-fiqa']))
  if (results.answers) charts.append(answerChart(results.answers))
}
