// Takes the pictures for the README and the preview that is shown when somebody shares the link.
// node tools/pictures.mjs <address of the website>
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'

const require = createRequire(execSync('npm root -g').toString().trim() + '/')
const { chromium } = require('playwright')
const site = process.argv[2]
const to = name => new URL(`../${name}`, import.meta.url).pathname

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
async function open(width, height, scale) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale })
  await page.goto(site)
  await page.waitForSelector('#samples button')
  await page.waitForTimeout(1500)
  return page
}

const page = await open(1440, 900, 2)
await page.click('#samples button:nth-child(1)')
await page.waitForTimeout(1700)
await page.screenshot({ path: to('docs/search.png') })
await page.waitForFunction(() => document.getElementById('status').textContent.includes('recorded'), null, { timeout: 90000 })
await page.waitForTimeout(3000)
await page.screenshot({ path: to('docs/answer.png') })
await (await page.$('#numbers')).screenshot({ path: to('docs/numbers.png') })

const share = await open(1200, 630, 1)
await share.click('#samples button:nth-child(1)')
await share.waitForFunction(() => document.getElementById('status').textContent.includes('recorded'), null, { timeout: 90000 })
await share.waitForTimeout(500)
await share.evaluate(() => { document.getElementById('sheet').scrollTop = 0 })
await share.screenshot({ path: to('web/share.png') })

const phone = await open(390, 844, 2)
await phone.click('#samples button:nth-child(1)')
await phone.waitForFunction(() => document.getElementById('status').textContent.includes('recorded'), null, { timeout: 90000 })
await phone.waitForTimeout(1000)
await phone.screenshot({ path: to('docs/phone.png') })
await browser.close()
