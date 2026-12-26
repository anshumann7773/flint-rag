// Records the example questions of the website. Every answer comes from the same engine that visitors
// run, in a real browser: node tools/record.mjs <address of the web folder> <address of the language model>
import { createRequire } from 'node:module'
import { writeFileSync } from 'node:fs'
import { execSync } from 'node:child_process'

const require = createRequire(execSync('npm root -g').toString().trim() + '/')
const { chromium } = require('playwright')
const [site, writer] = process.argv.slice(2)
const QUESTIONS = [
  'Which animal was brought into the Black Sea by accident?',
  'How much dust does the wind carry from the Sahara to the Amazon?',
  'What do killer T cells do?',
  'What killed so many people in Europe in the 14th century?',
  'What part of a steam engine makes the steam even hotter?',
  'Who won the football World Cup in 2022?',
]

const browser = await chromium.launch()
const page = await browser.newPage()
page.on('console', m => console.log(m.text()))
await page.goto(`${site}/icon.svg`)
const result = await page.evaluate(async ({ questions, writer }) => {
  const { Engine } = await import('./engine.js')
  let events = []
  const engine = new Engine((name, value) => events.push([name, value]))
  await engine.start()
  for (const [i, url] of [new URL('models/bge-small-q8.gguf', location.href).href, new URL('models/minilm-q8.gguf', location.href).href, writer].entries()) await engine.ask('model', i, url)
  await engine.ask('open', new URL('example.flint', location.href).href)
  const all = []
  for (const question of questions) { // one after the other, as visitors do
    events = []
    const start = performance.now()
    await engine.ask('search', question, true)
    const searched = performance.now()
    await engine.ask('answer')
    const get = name => events.filter(e => e[0] === name).map(e => e[1])
    const pieces = get('piece')
    all.push({ question, found: get('found')[0], tokens: get('prompt')[0], pieces })
    const text = new TextDecoder().decode(new Uint8Array(pieces.flatMap(p => p.bytes)))
    console.log(`${question}\n  ${text}\n  search ${(searched - start) | 0} ms, answer ${(performance.now() - searched) | 0} ms for ${get('prompt')[0]} + ${pieces.length} tokens`)
  }
  return all
}, { questions: QUESTIONS.slice(0, process.env.LIMIT), writer })
writeFileSync(new URL('../web/recorded.json', import.meta.url), JSON.stringify(result))
await browser.close()
