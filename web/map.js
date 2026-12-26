// Draws the library as a field of flint shards, one for each passage, with WebGL and nothing else.
// Shards that a search touches begin to glow.

const SHARD = `#version 300 es
layout(location=0) in vec3 corner; layout(location=1) in vec3 normal;
layout(location=2) in vec3 place; layout(location=3) in vec4 turn; layout(location=4) in vec2 look;
uniform mat4 view; uniform vec3 eye; uniform float size;
out float light; out float heat; out float tone; out float far;
vec3 spin(vec3 v, vec4 q) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
void main() {
  vec3 p = place + spin(corner, turn) * size * (1.0 + 1.1 * look.x);
  vec3 n = spin(normal, turn);
  light = 0.30 + 0.70 * max(dot(n, normalize(vec3(0.4, 0.8, 0.5))), 0.0) + 0.35 * pow(max(dot(n, normalize(eye - p)), 0.0), 8.0);
  heat = look.x; tone = look.y; far = distance(eye, p);
  gl_Position = view * vec4(p, 1.0);
}`
const SHARD_COLOR = `#version 300 es
precision highp float;
in float light; in float heat; in float tone; in float far; out vec4 color;
void main() {
  vec3 stone = mix(vec3(0.30, 0.34, 0.39), vec3(0.62, 0.60, 0.55), tone);
  vec3 fire = mix(vec3(0.95, 0.36, 0.08), vec3(1.0, 0.86, 0.60), heat * light);
  vec3 c = mix(stone * light, fire * (0.65 + 0.5 * light), smoothstep(0.0, 0.5, heat));
  float mist = clamp((far - 2.2) / 3.2, 0.0, 0.82) * (1.0 - 0.8 * heat);
  color = vec4(mix(c, vec3(0.078, 0.090, 0.105), mist), 1.0);
}`
const LINE = `#version 300 es
layout(location=0) in vec3 place; layout(location=1) in float strength;
uniform mat4 view; out float s;
void main() { s = strength; gl_Position = view * vec4(place, 1.0); }`
const LINE_COLOR = `#version 300 es
precision highp float; in float s; out vec4 color; uniform vec3 tint;
void main() { color = vec4(tint * s, 1.0); }`
const GLOW = `#version 300 es
layout(location=0) in vec3 place; layout(location=1) in float heat;
uniform mat4 view; uniform float pixels; out float h;
void main() { h = heat; gl_Position = view * vec4(place, 1.0); gl_PointSize = heat * pixels / gl_Position.w; }`
const GLOW_COLOR = `#version 300 es
precision highp float; in float h; out vec4 color;
void main() { float d = length(gl_PointCoord - 0.5) * 2.0; float a = pow(max(1.0 - d, 0.0), 2.6) * h; color = vec4(vec3(1.0, 0.48, 0.14) * a * 0.75, 1.0); }`

/** A stone with sharp edges: an eight-sided double pyramid, pulled out of shape. */
function shard() {
  const top = [0.1, 1.25, 0], bottom = [-0.15, -0.95, 0.1]
  const ring = [[0.75, 0.1, 0.1], [0.15, -0.1, 0.55], [-0.6, 0.15, 0.2], [-0.1, 0, -0.5]]
  const out = []
  for (let i = 0; i < 4; i++) {
    const a = ring[i], b = ring[(i + 1) % 4]
    for (const [p, q, r] of [[top, b, a], [bottom, a, b]]) {
      const u = q.map((v, d) => v - p[d]), w = r.map((v, d) => v - p[d])
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
      const length = Math.hypot(...n)
      for (const c of [p, q, r]) out.push(...c, ...n.map(v => v / length))
    }
  }
  return new Float32Array(out)
}

const random = seed => { const x = Math.sin(seed * 127.1) * 43758.5453; return x - Math.floor(x) }
const subtract = (a, b) => a.map((v, i) => v - b[i])
const unit = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l) }
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

export class Map3D {
  constructor(canvas, labels, onHover) {
    this.canvas = canvas
    this.labels = labels
    this.onHover = onHover
    this.count = 0
    this.angle = 0.6
    this.tilt = 0.28
    this.distance = 3.1
    this.target = [0, 0, 0]
    this.goal = { distance: 3.1, target: [0, 0, 0] }
    this.path = []
    this.calm = matchMedia('(prefers-reduced-motion: reduce)').matches
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false })
    if (!gl) return
    this.shards = this.program(SHARD, SHARD_COLOR)
    this.lines = this.program(LINE, LINE_COLOR)
    this.glow = this.program(GLOW, GLOW_COLOR)
    this.listen()
    new ResizeObserver(() => this.resize()).observe(canvas)
    this.resize()
    const loop = time => { this.frame(time); requestAnimationFrame(loop) }
    requestAnimationFrame(loop)
  }

  program(vertex, fragment) {
    const gl = this.gl, program = gl.createProgram()
    for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind)
      gl.shaderSource(shader, source)
      gl.compileShader(shader)
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader))
      gl.attachShader(program, shader)
    }
    gl.linkProgram(program)
    return program
  }

  /** A list of numbers on the graphics card. `parts` says how many numbers each input takes. */
  buffer(data, parts, first = 0, each = 0, usage = this.gl.STATIC_DRAW) {
    const gl = this.gl, buffer = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
    gl.bufferData(gl.ARRAY_BUFFER, data, usage)
    const stride = parts.reduce((a, b) => a + b) * 4
    let offset = 0
    parts.forEach((size, i) => {
      gl.enableVertexAttribArray(first + i)
      gl.vertexAttribPointer(first + i, size, gl.FLOAT, false, stride, offset)
      gl.vertexAttribDivisor(first + i, each)
      offset += size * 4
    })
    return buffer
  }

  /** Shows a new library. */
  show({ documents, owners, links }, places) {
    const gl = this.gl
    if (!gl) return
    const count = this.count = owners.length
    this.places = places
    this.owners = owners
    this.heat = new Float32Array(count)
    this.heatGoal = new Float32Array(count)
    this.path = []
    this.size = 0.030 * Math.cbrt(1200 / Math.max(count, 60))

    this.shardArray = gl.createVertexArray()
    gl.bindVertexArray(this.shardArray)
    this.buffer(shard(), [3, 3])
    const still = new Float32Array(count * 7)
    for (let i = 0; i < count; i++) {
      const axis = unit([random(i) - 0.5, random(i + 0.3) - 0.5, random(i + 0.7) - 0.5]), half = random(i + 0.9) * Math.PI
      still.set([...places.subarray(i * 3, i * 3 + 3), ...axis.map(v => v * Math.sin(half)), Math.cos(half)], i * 7)
    }
    this.buffer(still, [3, 4], 2, 1)
    this.looks = new Float32Array(count * 2)
    for (let i = 0; i < count; i++) this.looks[i * 2 + 1] = random(owners[i] + 0.37) ** 1.6
    this.looksBuffer = this.buffer(this.looks, [2], 4, 1, gl.DYNAMIC_DRAW)

    this.glowArray = gl.createVertexArray()
    gl.bindVertexArray(this.glowArray)
    this.buffer(places, [3])
    this.heatBuffer = this.buffer(this.heat, [1], 1, 0, gl.DYNAMIC_DRAW)

    const web = new Float32Array(links.length * 4)
    links.forEach((p, i) => web.set([...places.subarray(p * 3, p * 3 + 3), 1], i * 4))
    this.webArray = gl.createVertexArray()
    gl.bindVertexArray(this.webArray)
    this.buffer(web, [3, 1])
    this.webCount = links.length

    this.pathArray = gl.createVertexArray()
    gl.bindVertexArray(this.pathArray)
    this.pathBuffer = this.buffer(new Float32Array(8), [3, 1], 0, 0, gl.DYNAMIC_DRAW)
    gl.bindVertexArray(null)
    this.nameDocuments(documents)
    this.rest()
  }

  place(i) {
    return [this.places[i * 3], this.places[i * 3 + 1], this.places[i * 3 + 2]]
  }

  /** Each name stands where most of the document's passages are. */
  nameDocuments(documents) {
    this.labels.replaceChildren()
    this.names = documents.slice(0, 60).map((name, d) => {
      const own = this.owners.flatMap((o, i) => (o === d ? [i] : []))
      if (!own.length) return null
      const middle = [0, 1, 2].map(axis => {
        const sorted = own.map(i => this.places[i * 3 + axis]).sort((a, b) => a - b)
        return sorted[sorted.length >> 1]
      })
      const element = document.createElement('span')
      element.textContent = name.length > 34 ? name.slice(0, 32) + '…' : name
      this.labels.append(element)
      return { element, middle, size: own.length, document: d }
    }).filter(Boolean)
  }

  /** Goes back to the view of everything. */
  rest() {
    this.run = null // stops a search that is still being played
    this.heatGoal.fill(0)
    this.path = []
    this.goal = { distance: 3.1, target: [0, 0, 0] }
  }

  /** Plays a search: the steps one after another, then the passages that were found. */
  async search(steps, found) {
    if (!this.gl || !this.count) return
    this.rest()
    const run = this.run = Symbol()
    const count = steps.length / 3
    const length = this.calm ? 0 : 1900
    const begin = performance.now()
    for (let done = 0; done < count;) {
      const share = length ? Math.min((performance.now() - begin) / length, 1) : 1
      // The first steps are long jumps on the upper levels. Show them slower than the rest.
      const until = Math.ceil(count * share ** 1.9)
      for (; done < until; done++) {
        const [level, from, to] = steps.slice(done * 3, done * 3 + 3)
        this.path.push({ from, to, born: performance.now(), level })
        this.heat[to] = Math.max(this.heat[to], 0.75)
        this.heatGoal[to] = 0.10
      }
      await new Promise(requestAnimationFrame)
      if (this.run !== run) return
    }
    found.forEach((p, i) => { this.heat[p] = 1; this.heatGoal[p] = i ? 0.75 : 1 })
    const middle = [0, 1, 2].map(d => found.reduce((sum, p) => sum + this.places[p * 3 + d], 0) / found.length)
    this.goal = { distance: 2.0, target: middle.map(v => v * 0.8) }
    this.found = found
  }

  resize() {
    const ratio = Math.min(devicePixelRatio, 2)
    this.canvas.width = Math.max(1, this.canvas.clientWidth * ratio)
    this.canvas.height = Math.max(1, this.canvas.clientHeight * ratio)
  }

  listen() {
    const canvas = this.canvas
    let held = null
    canvas.addEventListener('pointerdown', e => { held = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId) })
    canvas.addEventListener('pointerup', () => { held = null })
    canvas.addEventListener('pointercancel', () => { held = null })
    canvas.addEventListener('pointerleave', () => { this.pointer = null })
    canvas.addEventListener('pointermove', e => {
      const box = canvas.getBoundingClientRect()
      this.pointer = [e.clientX - box.left, e.clientY - box.top]
      if (!held) return
      this.angle -= (e.clientX - held[0]) * 0.006
      this.tilt = Math.max(-1.3, Math.min(1.3, this.tilt + (e.clientY - held[1]) * 0.006))
      this.touched = performance.now()
      held = [e.clientX, e.clientY]
    })
    canvas.addEventListener('wheel', e => {
      // Scrolling the page must stay possible, so zooming needs a pinch or the control key.
      if (!e.ctrlKey && !e.metaKey) return
      e.preventDefault()
      this.goal.distance = Math.max(0.6, Math.min(6, this.goal.distance * Math.exp(e.deltaY * 0.01)))
    }, { passive: false })
  }

  /** The matrix that turns places into screen positions. The picture is moved beside the reading panel. */
  look() {
    const { angle, tilt, distance, target } = this
    const eye = [
      target[0] + distance * Math.cos(tilt) * Math.sin(angle), target[1] + distance * Math.sin(tilt),
      target[2] + distance * Math.cos(tilt) * Math.cos(angle),
    ]
    const back = unit(subtract(eye, target)), right = unit(cross([0, 1, 0], back)), up = cross(back, right)
    const aspect = this.canvas.width / this.canvas.height, zoom = 1.75 * Math.min(1, aspect * 1.05), near = 0.05, far = 20
    const shift = this.shift ?? 0
    const rows = [right, up, back].map(axis => [...axis, -dot(axis, eye)])
    const depth = (far + near) / (near - far), depthMove = 2 * far * near / (near - far)
    const matrix = new Float32Array(16)
    for (let c = 0; c < 4; c++) {
      matrix[c * 4] = rows[0][c] * zoom / aspect - shift * rows[2][c]
      matrix[c * 4 + 1] = rows[1][c] * zoom
      matrix[c * 4 + 2] = rows[2][c] * depth
      matrix[c * 4 + 3] = -rows[2][c]
    }
    matrix[14] += depthMove
    return { matrix, eye }
  }

  onScreen(matrix, p) {
    const at = r => matrix[r] * p[0] + matrix[4 + r] * p[1] + matrix[8 + r] * p[2] + matrix[12 + r]
    const w = at(3)
    return [(at(0) / w + 1) / 2 * this.canvas.clientWidth, (1 - at(1) / w) / 2 * this.canvas.clientHeight, w]
  }

  frame(time) {
    const gl = this.gl
    const passed = Math.min((time - (this.last ?? time)) / 1000, 0.1)
    this.last = time
    if (!this.count || !this.canvas.width || (this.hidden ?? false)) return
    const ease = 1 - Math.exp(-passed * 2.2)
    this.distance += (this.goal.distance - this.distance) * ease
    this.target = this.target.map((v, d) => v + (this.goal.target[d] - v) * ease)
    if (!this.calm && time - (this.touched ?? -1e9) > 2500) this.angle += passed * 0.05
    const cool = 1 - Math.exp(-passed * 1.6)
    for (let i = 0; i < this.count; i++) {
      this.heat[i] += (this.heatGoal[i] - this.heat[i]) * cool
      this.looks[i * 2] = this.heat[i]
    }
    const { matrix, eye } = this.look()

    gl.viewport(0, 0, this.canvas.width, this.canvas.height)
    gl.clearColor(0.078, 0.090, 0.105, 1)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.enable(gl.DEPTH_TEST)
    gl.disable(gl.BLEND)
    gl.useProgram(this.shards)
    gl.uniformMatrix4fv(gl.getUniformLocation(this.shards, 'view'), false, matrix)
    gl.uniform3fv(gl.getUniformLocation(this.shards, 'eye'), eye)
    gl.uniform1f(gl.getUniformLocation(this.shards, 'size'), this.size)
    gl.bindVertexArray(this.shardArray)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.looksBuffer)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.looks)
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 24, this.count)

    // Everything that shines is added to what is there.
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE)
    gl.depthMask(false)
    gl.useProgram(this.lines)
    gl.uniformMatrix4fv(gl.getUniformLocation(this.lines, 'view'), false, matrix)
    const tint = gl.getUniformLocation(this.lines, 'tint')
    gl.uniform3f(tint, 0.035, 0.040, 0.046)
    gl.bindVertexArray(this.webArray)
    gl.drawArrays(gl.LINES, 0, this.webCount)
    if (this.path.length) {
      const points = new Float32Array(this.path.length * 8)
      this.path.forEach(({ from, to, born, level }, i) => {
        const age = (performance.now() - born) / 1000
        const strength = (level ? 0.35 : 0.10) + 0.9 * Math.exp(-age * 2)
        points.set([...this.place(from), strength * 0.4, ...this.place(to), strength], i * 8)
      })
      gl.uniform3f(tint, 1.0, 0.50, 0.16)
      gl.bindVertexArray(this.pathArray)
      gl.bindBuffer(gl.ARRAY_BUFFER, this.pathBuffer)
      gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW)
      gl.drawArrays(gl.LINES, 0, this.path.length * 2)
    }
    gl.useProgram(this.glow)
    gl.uniformMatrix4fv(gl.getUniformLocation(this.glow, 'view'), false, matrix)
    gl.uniform1f(gl.getUniformLocation(this.glow, 'pixels'), this.canvas.height * 0.34)
    gl.bindVertexArray(this.glowArray)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.heatBuffer)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.heat)
    gl.drawArrays(gl.POINTS, 0, this.count)
    gl.depthMask(true)
    gl.bindVertexArray(null)
    this.placeNames(matrix)
    this.hover(matrix)
  }

  /** Puts the names of documents on the picture, the closest first, and leaves out what would overlap. */
  placeNames(matrix) {
    const hot = new Set(this.path.length ? (this.found ?? []).map(p => this.owners[p]) : [])
    const taken = []
    const names = this.names.map(name => ({ ...name, at: this.onScreen(matrix, name.middle), hot: hot.has(name.document) }))
    names.sort((a, b) => b.hot - a.hot || b.size / b.at[2] - a.size / a.at[2])
    for (const { element, at: [x, y, w], hot } of names) {
      const half = element.offsetWidth / 2 + 8
      const free = x - half > (this.left ?? 0) && x + half < this.canvas.clientWidth && y > 70 && y < this.canvas.clientHeight - (this.left ? 72 : 20)
        && !taken.some(t => Math.abs(t.x - x) < t.half + half && Math.abs(t.y - y) < 24)
      element.className = hot ? 'hot' : ''
      element.style.opacity = free && w > 0.3 ? (hot ? 1 : Math.max(0, Math.min(0.8, 3.7 - w))) : 0
      element.style.transform = `translate(${(x - element.offsetWidth / 2).toFixed(1)}px, ${(y - 10).toFixed(1)}px)`
      if (free) taken.push({ x, y, half })
    }
  }

  hover(matrix) {
    let best = null
    if (this.pointer) {
      let least = 14 ** 2
      for (let i = 0; i < this.count; i++) {
        const [x, y, w] = this.onScreen(matrix, this.place(i))
        const d = (x - this.pointer[0]) ** 2 + (y - this.pointer[1]) ** 2
        if (w > 0 && d < least) [least, best] = [d, { passage: i, x, y }]
      }
    }
    this.onHover(best)
  }
}
