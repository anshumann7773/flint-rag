// Browsers only share memory between workers if the page is sent with two special headers. GitHub
// Pages can't send them, so this script adds them. It also keeps the site, which then works offline.

const CACHE = 'flint-site'

self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()))

self.addEventListener('fetch', event => {
  const { request } = event
  const own = new URL(request.url).origin === location.origin
  // Models are large and are kept by worker.js.
  if (!own || request.method !== 'GET' || request.url.endsWith('.gguf')) return
  event.respondWith(answer(request))
})

async function answer(request) {
  const cache = await caches.open(CACHE)
  let response
  try {
    response = await fetch(request)
    if (response.ok) cache.put(request, response.clone()).catch(() => {})
  } catch (error) {
    response = await cache.match(request, { ignoreSearch: true })
    if (!response) throw error
  }
  const headers = new Headers(response.headers)
  headers.set('Cross-Origin-Opener-Policy', 'same-origin')
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp')
  headers.set('Cross-Origin-Resource-Policy', 'same-origin')
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
}
