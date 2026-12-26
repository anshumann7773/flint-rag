// Talks to the worker. Every call returns a promise, and events go to the listener.

/** A tiny program that uses the newest vector instruction. If the browser refuses it, take the other build. */
const RELAXED = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0,
  65, 1, 253, 15, 65, 1, 253, 15, 253, 128, 2, 11,
])

export class Engine {
  constructor(listener) {
    this.listener = listener
    this.waiting = []
    this.worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' })
    this.worker.onmessage = ({ data: [event, value] }) => {
      if (event === 'done') {
        const { resolve, reject } = this.waiting.shift()
        const failure = this.failure
        this.failure = null
        failure ? reject(new Error(failure)) : resolve(value)
      } else if (event === 'error') this.failure = value
      else this.listener(event, value)
    }
    this.worker.onerror = event => {
      this.waiting.splice(0).forEach(w => w.reject(new Error(event.message || 'The engine stopped.')))
    }
  }

  ask(...message) {
    return new Promise((resolve, reject) => {
      this.waiting.push({ resolve, reject })
      this.worker.postMessage(message)
    })
  }

  /** Returns how many processor cores are used. */
  async start() {
    const kind = WebAssembly.validate(RELAXED) ? 'relaxed' : 'plain'
    const module = await WebAssembly.compileStreaming(fetch(new URL(`flint-${kind}.wasm`, import.meta.url)))
    // Half of the cores of most laptops are slow ones, and waiting for them costs more than they help.
    const cores = navigator.hardwareConcurrency || 4
    return this.ask('start', module, Math.min(cores > 4 ? Math.ceil(cores / 2) : cores, 8) - 1)
  }
}
