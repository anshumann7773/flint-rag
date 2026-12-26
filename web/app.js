import { Engine } from './engine.js'
import { Map3D } from './map.js'
import { fillArticle } from './article.js'

const MODELS = {
  search: ['models/bge-small-q8.gguf', 'models/minilm-q8.gguf'],
  writer: 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf',
}
const EXAMPLE = 'example.flint'

const $ = id => document.getElementById(id)
const make = (tag, text = '', name = '') => Object.assign(document.createElement(tag), { textContent: text, className: name })
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))
const count = n => n.toLocaleString('en')

const state = { library: null, isExample: true, loaded: { search: false, writer: false }, words: [], hits: [], asked: 0 }
const map = new Map3D($('map'), $('labels'), showHint)

// ---- Events from the engine ----

let onDownload = () => {}, onProgress = () => {}, onFound = () => {}
const engine = new Engine((event, value) => {
  if (event === 'library') state.library = value
  else if (event === 'places') showLibrary(value)
  else if (event === 'download') onDownload(...value)
  else if (event === 'progress') onProgress(...value)
  else if (event === 'found') onFound(value)
  else if (event === 'piece') addPiece(value)
  else if (event === 'file') saveFile(value)
})

function showLibrary(places) {
  const { documents, owners } = state.library
  map.show(state.library, places)
  const what = `${count(documents.length)} ${documents.length === 1 ? 'document' : 'documents'}, ${count(owners.length)} passages`
  $('library').textContent = state.isExample ? `Example: ${documents.length} Wikipedia articles, ${count(owners.length)} passages.` : `Your library: ${what}.`
  $('legend').textContent = owners.length ? 'Each shard is one passage. Close together means similar in meaning. Drag to turn.' : ''
  $('back').hidden = state.isExample
  $('keep').hidden = state.isExample || !owners.length
}

function showHint(found) {
  const hint = $('hint')
  hint.hidden = !found
  if (!found) return
  const { documents, owners, beginnings } = state.library
  hint.replaceChildren(make('b', documents[owners[found.passage]]), `${beginnings[found.passage]}…`)
  const right = found.x > innerWidth - 320
  hint.style.left = `${right ? found.x - 296 : found.x + 16}px`
  hint.style.top = `${Math.min(found.y + 12, $('stage').clientHeight - 130)}px`
}

// ---- What is going on, in words and with a bar ----

function say(text, isWrong = false) {
  const line = make('p', text, isWrong ? 'wrong' : '')
  $('status').replaceChildren(...(text ? [line] : []))
  return line
}

function sayWithBar(text) {
  say(text)
  const bar = make('div', '', 'bar'), inner = make('i')
  bar.append(inner)
  $('status').append(bar)
  return (done, total) => { inner.style.width = `${total ? done / total * 100 : 0}%` }
}

const megabytes = n => `${Math.round(n / 1e6)} MB`

async function loadSearch() {
  if (state.loaded.search) return
  const move = sayWithBar('Getting the two search models, 61 MB. Your browser keeps them for next time.')
  const sizes = [36.1e6, 24.7e6]
  for (const [i, url] of MODELS.search.entries()) {
    onDownload = done => move(done + (i ? sizes[0] : 0), sizes[0] + sizes[1])
    await engine.ask('model', i, url)
  }
  state.loaded.search = true
}

async function loadWriter() {
  const line = say('')
  const move = sayWithBar('Getting the language model.')
  onDownload = (done, total) => {
    move(done, total)
    $('status').firstChild.textContent = `Getting the language model: ${megabytes(done)} of ${megabytes(total)}. Your browser keeps it for next time.`
  }
  line.remove()
  await engine.ask('model', 2, MODELS.writer)
  state.loaded.writer = true
}

// ---- Asking ----

async function ask(question) {
  const turn = ++state.asked
  const current = () => turn === state.asked
  $('stage').classList.add('asked')
  $('question').value = question
  $('result').hidden = false
  $('answer').replaceChildren()
  $('answer').classList.remove('writing')
  $('passages').replaceChildren()
  state.words = []
  state.hits = []
  say('')
  const recorded = state.isExample && state.recorded?.find(r => r.question === question)
  try {
    if (recorded && !(state.loaded.search && state.loaded.writer)) await replay(recorded, current)
    else await live(question, current)
  } catch (error) {
    if (current()) say(`${error.message[0].toUpperCase()}${error.message.slice(1)}.`, true)
  }
  if (current()) $('answer').classList.remove('writing')
}

/** The example questions show a recorded run until the models are here, so that nobody has to wait first. */
async function replay({ found, pieces, tokens }, current) {
  await showFound(found, current)
  if (!current()) return
  $('answer').classList.add('writing')
  for (const piece of pieces) {
    await wait(55)
    if (!current()) return
    addPiece(piece)
  }
  const line = say(`${searched(found)} Then the language model read ${count(tokens)} tokens and wrote this. The run was recorded. Type a question of your own to run it live.`)
  $('status').append(line)
}

async function live(question, current) {
  if (!state.library.owners.length) throw new Error('add a file first')
  await loadSearch()
  if (!current()) return
  say('Searching')
  let found
  onFound = value => { found = value }
  await engine.ask('search', question, true)
  if (!current()) return
  await showFound(found, current)
  if (!current()) return
  if (!state.loaded.writer) {
    if (!(await offerWriter(found))) return
    if (!current()) return
    await engine.ask('search', question, true)
  }
  const move = sayWithBar('Reading the passages')
  onProgress = move
  $('answer').classList.add('writing')
  const begin = performance.now()
  await engine.ask('answer')
  if (!current()) return
  say(`${searched(found)} Reading and writing took ${((performance.now() - begin) / 1000).toFixed(1)} s, all in this tab.`)
}

const searched = found => `Compared the question with ${count(Math.min(found.compared, state.library.owners.length))} of ${count(state.library.owners.length)} passages.`

/** The language model is large, so it is only loaded if the visitor wants it. */
function offerWriter(found) {
  say(`${searched(found)} These passages fit best.`)
  const box = make('div', 'To write an answer from them, Flint needs its language model once: 639 MB.', 'offer')
  const button = Object.assign(make('button', 'Load it and write the answer'), { type: 'button' })
  box.append(document.createElement('br'), button)
  $('status').append(box)
  const asked = state.asked
  return new Promise((resolve, reject) => {
    button.onclick = () => loadWriter().then(() => resolve(asked === state.asked), reject)
  })
}

async function showFound(found, current) {
  state.hits = found.hits.map(hit => ({ ...hit, light: new Float32Array(hit.text.length) }))
  const light = map.search(found.steps, found.hits.map(h => h.passage))
  await Promise.race([light, wait(2200)])
  if (current()) $('passages').replaceChildren(...state.hits.map(describeHit))
}

function describeHit(hit) {
  const item = make('li'), text = make('p', hit.text, 'text short')
  const places = [hit.words && `word search: place ${hit.words}`, hit.meaning && `meaning: place ${hit.meaning}`].filter(Boolean)
  item.append(make('h3', hit.title), make('p', `Found by ${places.join(', ')}`, 'why'), text)
  item.onclick = () => text.classList.toggle('short')
  hit.element = text
  return item
}

// ---- The answer, and where the model looked ----

let decoder = new TextDecoder()

function addPiece({ bytes, looks }) {
  if (!state.words.length) {
    decoder = new TextDecoder()
    $('answer').classList.add('writing')
  }
  const text = decoder.decode(new Uint8Array(bytes), { stream: true })
  let word = state.words.at(-1)
  if (!word || /^\s/.test(text)) {
    word = { looks: [], element: make('span') }
    word.element.onpointerenter = () => shine([word])
    word.element.onpointerleave = () => shine(state.words)
    state.words.push(word)
    $('answer').append(text.match(/^\s*/)[0], word.element)
  }
  word.element.textContent += text.trimStart()
  word.looks.push(looks)
  // The best-lit piece of a word stands for the whole word.
  const strength = Math.max(...word.looks.map(l => l.reduce((sum, look) => sum + look[3], 0)))
  word.element.style.setProperty('--light', Math.min(0.85, strength).toFixed(2))
  shine(state.words)
}

/** Lights up the parts of the passages that the model looked at for these words of the answer. */
function shine(words) {
  for (const [i, hit] of state.hits.entries()) {
    if (!hit.element) continue
    hit.light.fill(0)
    for (const looks of words.flatMap(w => w.looks)) {
      for (const [source, from, to, weight] of looks) {
        if (source === i) for (let c = from; c < to; c++) hit.light[c] = Math.max(hit.light[c], weight)
      }
    }
    const parts = hit.text.match(/\s+|\S+/g) ?? []
    let at = 0
    const nodes = parts.map(part => {
      const light = Math.max(...hit.light.subarray(at, at + part.length))
      at += part.length
      if (light < 0.06 || !part.trim()) return part
      const mark = make('mark', part)
      mark.style.setProperty('--light', Math.min(0.9, light * 1.5).toFixed(2))
      return mark
    })
    hit.element.replaceChildren(...nodes)
    if (nodes.some(n => n instanceof Element)) hit.element.classList.remove('short')
  }
}

// ---- Your own files ----

async function addFiles(files) {
  if (!files.length) return
  const turn = ++state.asked
  $('result').hidden = false
  $('answer').replaceChildren()
  $('passages').replaceChildren()
  $('stage').classList.add('asked')
  const failed = []
  try {
    const saved = files.find(f => f.name.endsWith('.flint'))
    if (saved) {
      state.isExample = false
      await engine.ask('open', new Uint8Array(await saved.arrayBuffer()))
    } else {
      await loadSearch()
      if (state.isExample) {
        state.isExample = false
        await engine.ask('open', null)
      }
      for (const file of files) {
        onProgress = sayWithBar(`Reading ${file.name}`)
        const name = file.name.replace(/\.[a-z]+$/i, '')
        await engine.ask('add', name, new Uint8Array(await file.arrayBuffer())).catch(error => failed.push(`${file.name}: ${error.message}.`))
      }
    }
    if (turn === state.asked) say(state.library.owners.length ? 'Ready. Ask something about your files.' : '')
  } catch (error) {
    failed.push(`${error.message}.`)
  }
  for (const text of failed) $('status').append(make('p', text, 'wrong'))
  $('samples').hidden = !state.isExample
  $('question').value = ''
  $('question').focus()
}

function saveFile(bytes) {
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([bytes])), download: 'my-library.flint' })
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000)
}

// ---- The page ----

$('form').onsubmit = event => {
  event.preventDefault()
  const question = $('question').value.trim()
  if (question) ask(question)
}
$('question').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    $('form').requestSubmit()
  }
}
$('add').onclick = () => $('files').click()
$('files').onchange = () => addFiles([...$('files').files]).finally(() => { $('files').value = '' })
$('keep').onclick = () => engine.ask('save')
$('back').onclick = async () => {
  state.asked++
  state.isExample = true
  $('samples').hidden = false
  $('result').hidden = true
  $('stage').classList.remove('asked')
  $('question').value = ''
  await engine.ask('open', EXAMPLE)
}
addEventListener('dragover', event => { event.preventDefault(); document.body.classList.add('dropping') })
addEventListener('dragleave', event => { if (!event.relatedTarget) document.body.classList.remove('dropping') })
addEventListener('drop', event => {
  event.preventDefault()
  document.body.classList.remove('dropping')
  addFiles([...event.dataTransfer.files])
})

/** Moves the picture out from under the sheet. */
function arrange() {
  const wide = innerWidth > 860
  map.shift = wide ? 548 / innerWidth : 0
  map.left = wide ? 560 : 0
}
addEventListener('resize', arrange)
arrange()
new IntersectionObserver(([entry]) => { map.hidden = !entry.isIntersecting }).observe($('stage'))

async function begin() {
  // sw.js makes shared memory possible. It only works after the page was loaded once more.
  if ('serviceWorker' in navigator) {
    const ready = navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready)
    // Some browsers don't allow it. Then the engine works without helpers.
    await Promise.race([ready, wait(4000)]).catch(() => {})
    if (!crossOriginIsolated && !sessionStorage.reloaded) {
      sessionStorage.reloaded = 'yes'
      location.reload()
      return
    }
  }
  fillArticle()
  state.recorded = await (await fetch('recorded.json')).json()
  await engine.start()
  await engine.ask('open', EXAMPLE)
  for (const { question } of state.recorded) {
    const button = Object.assign(make('button', question), { type: 'button' })
    button.onclick = () => ask(question)
    $('samples').append(button)
  }
  const wanted = new URLSearchParams(location.search).get('q')
  if (wanted) return ask(wanted)
}
begin().catch(error => { $('result').hidden = false; say(`Flint could not start: ${error.message}`, true) })
