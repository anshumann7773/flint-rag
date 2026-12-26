// Runs the engine away from the page, so that the page never stops moving.
// The first worker is in charge. It starts helpers that run the same program on the same memory.

const EVENTS = ['error', 'progress', 'library', 'places', 'found', 'piece', 'file', 'prompt'] // as in src/wasm.rs
const PAGES = 49152 // 3 GB at most, in steps of 64 KB. Only what is used is taken.
const STACK = 1 << 20

let engine, memory, download

const imports = {
  host_read(start, to, length) {
    // The model file is a list of pieces as they came in. Copy what is asked for.
    const target = new Uint8Array(memory.buffer, to, length)
    let piece = download.starts.findLastIndex(s => s <= start)
    for (let done = 0; done < length; piece++) {
      const from = start + done - download.starts[piece]
      const part = download.pieces[piece].subarray(from, from + length - done)
      target.set(part, done)
      done += part.length
    }
  },
  host_event(kind, from, length) {
    const bytes = new Uint8Array(memory.buffer, from, length).slice()
    const name = EVENTS[kind]
    if (name === 'places') postMessage([name, new Float32Array(bytes.buffer)])
    else if (name === 'file') postMessage([name, bytes])
    else if (name === 'error') postMessage([name, new TextDecoder().decode(bytes)])
    else postMessage([name, JSON.parse(new TextDecoder().decode(bytes))])
  },
  host_milliseconds: () => performance.now(),
}

async function start(module, helpers) {
  memory = new WebAssembly.Memory({ initial: 64, maximum: PAGES, shared: true })
  engine = (await WebAssembly.instantiate(module, { env: { memory, ...imports } })).exports
  // Without permission to share memory (see sw.js) the engine works alone, only slower.
  if (!crossOriginIsolated) return 1
  for (let i = 0; i < helpers; i++) {
    const stack = engine.reserve(STACK) + STACK
    const locals = engine.reserve(engine.__tls_size.value + engine.__tls_align.value)
    const helper = new Worker(import.meta.url, { type: 'module' })
    const ready = new Promise(resolve => { helper.onmessage = resolve })
    helper.postMessage(['help', module, memory, stack, locals])
    await ready
    engine.join()
  }
  return helpers + 1
}

async function help(module, shared, stack, locals) {
  memory = shared
  engine = (await WebAssembly.instantiate(module, { env: { memory, ...imports } })).exports
  engine.__stack_pointer.value = stack & ~15
  const align = engine.__tls_align.value
  engine.__wasm_init_tls(Math.ceil(locals / align) * align)
  postMessage('ready')
  engine.help() // never returns
}

/** Copies bytes into the engine, which then owns them. */
function give(bytes) {
  const to = engine.reserve(bytes.length)
  new Uint8Array(memory.buffer, to, bytes.length).set(bytes)
  return [to, bytes.length]
}

/** Downloads a file in pieces. The browser keeps it, so the next visit needs no download. */
async function fetchPieces(url, report) {
  const cache = await globalThis.caches?.open('flint-models').catch(() => null)
  let response = await cache?.match(url)
  if (!response) {
    response = await fetch(url)
    if (!response.ok) throw new Error(`${url}: ${response.status}`)
    if (cache) cache.put(url, response.clone()).catch(() => {}) // a full disk is no reason to stop
  }
  const total = Number(response.headers.get('content-length')) || 0
  const pieces = [], starts = []
  let size = 0
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read()
    if (done) break
    pieces.push(value)
    starts.push(size)
    size += value.length
    report(size, total)
  }
  return { pieces, starts, size }
}

const actions = {
  start,
  help,
  async model(which, url) {
    download = await fetchPieces(url, (done, total) => postMessage(['download', [done, total]]))
    engine.load_model(which, download.size)
    download = null
  },
  /** Opens a library: from an address, from bytes, or an empty one. */
  async open(from) {
    const bytes = typeof from === 'string' ? new Uint8Array(await (await fetch(from)).arrayBuffer()) : from ?? new Uint8Array()
    engine.open_library(...give(bytes))
  },
  add(name, content) {
    const title = new TextEncoder().encode(name.replaceAll('\0', ''))
    const bytes = new Uint8Array(title.length + 1 + content.length)
    bytes.set(title)
    bytes.set(content, title.length + 1)
    engine.add_document(...give(bytes))
  },
  search: (question, judge) => engine.search(...give(new TextEncoder().encode(question)), judge ? 1 : 0),
  answer: () => engine.answer(),
  save: () => engine.save_library(),
}

// One action after the other, in the order in which they were asked for.
let queue = Promise.resolve()
onmessage = ({ data: [action, ...rest] }) => {
  queue = queue.then(() => actions[action](...rest))
    .then(result => { if (action !== 'help') postMessage(['done', result]) })
    .catch(error => { postMessage(['error', String(error.message ?? error)]); postMessage(['done']) })
}
