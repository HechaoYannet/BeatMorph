/**
 * Host half of the Phira chart preview plugin.
 *
 * - finds RPEJSON charts in this BeatMorph checkout;
 * - stages a chart (without mutating it) into a private temporary directory;
 * - starts the bundled headless prpr engine on a loopback port;
 * - exposes the small JSON API the browser panel uses.
 *
 * The renderer itself is Phira's real prpr crate (see engine/).  No browser
 * source, network service or account is involved.
 */
import { promises as fs, existsSync, readdirSync, statSync } from 'node:fs'
import { spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { ZipArchive, normalizedPezInfo, parseInfoYaml, readPezInfo, setInfoScalar } from './lib/pez.js'

const PLUGIN_DIR = dirname(fileURLToPath(import.meta.url))
const ENGINE_EXE = join(PLUGIN_DIR, 'engine', 'bin', 'phira-preview-engine.exe')
const ENGINE_ASSETS = join(PLUGIN_DIR, 'engine', 'assets')
// The renderer is a separate process and may run with a narrower filesystem
// token than DSH itself.  Keeping transient staging under the plugin (inside
// the workspace) lets the engine write its ready handshake reliably; `.runtime`
// is private and removed when a session closes.
const RUNTIME_ROOT = join(PLUGIN_DIR, '.runtime')
const API_PATH = '/__phira-preview/api'
const API_BODY_LIMIT = 128 * 1024
const READY_TIMEOUT_MS = 45_000
const PEZ_FILE_LIMIT_BYTES = 256 * 1024 * 1024
const TRANSPARENT_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/l2fN0QAAAABJRU5ErkJggg==',
  'base64',
)

export const name = 'phira-preview'
export const inject = ['webServer']

function sendJson(res, status, value) {
  if (res.writableEnded) return
  const body = Buffer.from(JSON.stringify(value), 'utf8')
  res.statusCode = status
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.setHeader('Cache-Control', 'no-store')
  res.setHeader('Content-Length', body.length)
  res.end(body)
}

async function readJsonBody(req) {
  const chunks = []
  let size = 0
  for await (const chunk of req) {
    size += chunk.length
    if (size > API_BODY_LIMIT) throw new Error('request body too large')
    chunks.push(chunk)
  }
  if (chunks.length === 0) return {}
  const text = Buffer.concat(chunks).toString('utf8')
  try {
    const value = JSON.parse(text)
    return value && typeof value === 'object' ? value : {}
  } catch {
    throw new Error('invalid JSON request body')
  }
}

function toPosix(value) {
  return value.split(sep).join('/')
}

function clampNumber(value, fallback = 0) {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

function looksLikeZip(bytes) {
  return bytes.length >= 4
    && bytes[0] === 0x50 && bytes[1] === 0x4b
    && ((bytes[2] === 0x03 && bytes[3] === 0x04)
      || (bytes[2] === 0x05 && bytes[3] === 0x06)
      || (bytes[2] === 0x07 && bytes[3] === 0x08))
}

async function readMagic(abs) {
  const handle = await fs.open(abs, 'r')
  try {
    const buffer = Buffer.alloc(4)
    const { bytesRead } = await handle.read(buffer, 0, 4, 0)
    return buffer.subarray(0, bytesRead)
  } finally {
    await handle.close()
  }
}

function beatsOf(triple) {
  if (!Array.isArray(triple)) return 0
  return clampNumber(triple[0]) + clampNumber(triple[1]) / (clampNumber(triple[2], 1) || 1)
}

/** Convert an RPE beat to seconds using the chart's own BPM timeline. */
function beatsToSeconds(beats, bpmList) {
  if (!Array.isArray(bpmList) || bpmList.length === 0) return beats * 0.5
  const points = bpmList
    .map((it) => ({ beat: beatsOf(it.startTime), bpm: clampNumber(it.bpm, 120) || 120 }))
    .sort((a, b) => a.beat - b.beat)
  if (points[0].beat > 0) points.unshift({ beat: 0, bpm: 120 })
  let seconds = 0
  let prevBeat = points[0].beat
  let prevBpm = points[0].bpm
  for (let i = 1; i < points.length; i += 1) {
    const point = points[i]
    if (beats <= point.beat) break
    seconds += (point.beat - prevBeat) * 60 / prevBpm
    prevBeat = point.beat
    prevBpm = point.bpm
  }
  if (beats > prevBeat) seconds += (beats - prevBeat) * 60 / prevBpm
  return seconds
}

function analyzeChart(chart) {
  const meta = chart && typeof chart.META === 'object' ? chart.META : {}
  const lines = Array.isArray(chart?.judgeLineList) ? chart.judgeLineList : []
  const bpmList = Array.isArray(chart?.BPMList) ? chart.BPMList : []
  let notes = 0
  let holds = 0
  let maxBeats = 0
  for (const line of lines) {
    if (!line || typeof line !== 'object') continue
    for (const note of Array.isArray(line.notes) ? line.notes : []) {
      if (!note) continue
      notes += 1
      if (note.type === 2) holds += 1
      maxBeats = Math.max(maxBeats, beatsOf(note.startTime), beatsOf(note.endTime))
    }
    for (const layer of Array.isArray(line.eventLayers) ? line.eventLayers : []) {
      if (!layer) continue
      for (const key of ['alphaEvents', 'moveXEvents', 'moveYEvents', 'rotateEvents', 'speedEvents']) {
        for (const event of Array.isArray(layer[key]) ? layer[key] : []) {
          if (!event) continue
          maxBeats = Math.max(maxBeats, beatsOf(event.endTime), beatsOf(event.startTime))
        }
      }
    }
    if (line.extended && typeof line.extended === 'object') {
      for (const [key, value] of Object.entries(line.extended)) {
        if (!Array.isArray(value)) continue
        for (const event of value) {
          if (!event || typeof event !== 'object') continue
          maxBeats = Math.max(maxBeats, beatsOf(event.endTime), beatsOf(event.startTime))
        }
      }
    }
  }
  const computed = beatsToSeconds(maxBeats, bpmList) + 1.5
  return {
    name: typeof meta.name === 'string' ? meta.name : 'Untitled',
    composer: typeof meta.composer === 'string' ? meta.composer : '',
    charter: typeof meta.charter === 'string' ? meta.charter : '',
    level: typeof meta.level === 'string' ? meta.level : (typeof meta.level === 'number' ? `Lv.${meta.level}` : ''),
    lines: lines.length,
    notes,
    holds,
    duration: Math.max(1, computed),
  }
}

function mimeForAudio(filename) {
  switch (extname(filename).toLowerCase()) {
    case '.wav': return 'audio/wav'
    case '.ogg': return 'audio/ogg'
    case '.flac': return 'audio/flac'
    default: return 'audio/mpeg'
  }
}

function isInside(parent, child) {
  const rel = relative(parent, child)
  return rel !== '' && !rel.startsWith('..') && !isAbsolute(rel)
}

function safeStagePath(stageDir, name) {
  const target = resolve(stageDir, name)
  if (!isInside(stageDir, target)) return null
  return target
}

/**
 * @param {import('node:...').Context} ctx
 * @param {{workspace?: string}} [config]
 */
export function apply(ctx, config = {}) {
  const webServer = ctx.get('webServer') ?? ctx.webServer
  if (!webServer || typeof webServer.register !== 'function') return

  let configured = typeof config.workspace === 'string' && config.workspace.trim()
    ? config.workspace
    : ''
  if (!configured) {
    try {
      const wd = ctx.get('workingDirectory')
      configured = wd?.defaultDirectory || ''
    } catch { /* optional service */ }
  }
  if (!configured) {
    const repoCandidate = resolve(PLUGIN_DIR, '..', '..')
    if (existsSync(join(repoCandidate, 'beatmorph'))) configured = repoCandidate
  }
  const workspace = resolve(configured || process.cwd())

  /** @type {Map<string, any>} */
  const sessions = new Map()
  let catalogCache = null
  let catalogAt = 0
  let catalogPromise = null
  let audioMapCache = null

  const log = (...args) => {
    try { ctx.logger?.info?.('[phira-preview]', ...args) } catch { /* optional */ }
  }
  const logWarn = (...args) => {
    try { ctx.logger?.warn?.('[phira-preview]', ...args) } catch { /* optional */ }
  }

  function audioMap() {
    if (audioMapCache) return audioMapCache
    const audioDir = join(workspace, 'data', 'processed', 'audio')
    const map = new Map()
    try {
      for (const filename of readdirSync(audioDir)) {
        const dot = filename.indexOf('.')
        if (dot <= 0) continue
        const hash = filename.slice(0, dot)
        if (!map.has(hash)) map.set(hash, join(audioDir, filename))
      }
    } catch { /* audio is optional */ }
    audioMapCache = map
    return map
  }

  /** Metadata-only read of a packaged `.pez` (central directory + info.yml). */
  function makePezCatalogItem(abs) {
    const rel = toPosix(relative(workspace, abs))
    let stat
    try { stat = statSync(abs) } catch { return null }
    if (stat.size > PEZ_FILE_LIMIT_BYTES) {
      logWarn(`跳过过大的 PEZ：${rel}`)
      return null
    }
    let meta
    try {
      meta = readPezInfo(abs)
    } catch (error) {
      logWarn(`跳过无法读取的 PEZ ${rel}: ${error.message}`)
      return null
    }
    const info = normalizedPezInfo(meta.info, basename(abs).replace(/\.pez$/i, ''))
    const audioAvailable = Boolean(info.music && meta.entries.includes(info.music))
    return {
      id: `pez:${rel}`,
      source: 'pez',
      format: 'pez',
      path: rel,
      name: info.name,
      composer: info.composer,
      charter: info.charter,
      level: info.level || (info.difficulty != null ? `Lv.${info.difficulty}` : ''),
      difficulty: info.difficulty,
      duration: null,
      notes: null,
      lines: null,
      split: 'package',
      audioAvailable,
      packageEntries: meta.entries.length,
      _audioPath: null,
      _abs: abs,
      modifiedAt: stat.mtimeMs,
    }
  }

  async function buildCatalog(force = false) {
    if (!force && catalogCache && Date.now() - catalogAt < 15_000) return catalogCache
    if (!force && catalogPromise) return catalogPromise
    catalogPromise = (async () => {
      const charts = []
      const seen = new Set()
      const chartsRoot = join(workspace, 'data', 'processed', 'charts')
      const indexFiles = [
        join(workspace, 'data', 'processed', 'charts_clean_3000_v1.jsonl'),
        join(workspace, 'data', 'processed', 'charts_clean_600_v3.jsonl'),
      ]
      const audioByHash = audioMap()
      for (const indexPath of indexFiles) {
        let text
        try { text = await fs.readFile(indexPath, 'utf8') } catch { continue }
        for (const line of text.split(/\r?\n/)) {
          if (!line.trim()) continue
          let item
          try { item = JSON.parse(line) } catch { continue }
          if (!item || typeof item.chart_path !== 'string' || typeof item.chart_id !== 'number') continue
          const abs = resolve(chartsRoot, item.chart_path)
          if (!isInside(chartsRoot, abs) || seen.has(abs) || !existsSync(abs)) continue
          seen.add(abs)
          const audioPath = item.audio_sha1 ? audioByHash.get(String(item.audio_sha1)) : undefined
          charts.push({
            id: `curated:${toPosix(item.chart_path)}`,
            source: 'curated',
            path: toPosix(relative(workspace, abs)),
            name: typeof item.name === 'string' ? item.name : 'Untitled',
            composer: typeof item.composer === 'string' ? item.composer : '',
            charter: typeof item.charter === 'string' ? item.charter : '',
            level: typeof item.difficulty === 'number' ? `Lv.${item.difficulty}` : '',
            difficulty: typeof item.difficulty === 'number' ? item.difficulty : null,
            duration: clampNumber(item.audio_duration_s, 0) || null,
            notes: clampNumber(item.n_notes_playable, clampNumber(item.n_notes_raw, 0)),
            lines: clampNumber(item.n_lines_kept, 0),
            split: typeof item.split === 'string' ? item.split : '',
            audioAvailable: Boolean(audioPath && existsSync(audioPath)),
            _audioPath: audioPath || null,
            _abs: abs,
          })
        }
      }

      // Generated charts (chart.json) and packaged `.pez` files under runs/**.
      // Both are cheap to catalogue: pez reading touches only central dir +
      // info.yml, never the multi-MB chart/audio payloads.
      const runsRoot = join(workspace, 'runs')
      async function walk(dir, depth) {
        if (depth > 7) return
        let entries
        try { entries = await fs.readdir(dir, { withFileTypes: true }) } catch { return }
        for (const entry of entries) {
          if (entry.name === 'checkpoints' || entry.name === 'logs' || entry.name === 'window_cache' || entry.name === '.git') continue
          const full = join(dir, entry.name)
          if (entry.isDirectory()) {
            await walk(full, depth + 1)
            continue
          }
          if (!entry.isFile() || seen.has(full)) continue
          const isPez = /\.pez$/i.test(entry.name)
          if (entry.name !== 'chart.json' && !isPez) continue
          if (isPez) {
            let stat
            try { stat = await fs.stat(full) } catch { continue }
            if (stat.size > PEZ_FILE_LIMIT_BYTES) continue
            seen.add(full)
            const item = makePezCatalogItem(full)
            if (item) charts.push(item)
            continue
          }
          let stat
          try { stat = await fs.stat(full) } catch { continue }
          if (stat.size > 80 * 1024 * 1024) continue
          let parsed
          try { parsed = JSON.parse(await fs.readFile(full, 'utf8')) } catch { continue }
          if (!parsed || !Array.isArray(parsed.judgeLineList)) continue
          seen.add(full)
          const info = analyzeChart(parsed)
          charts.push({
            id: `generated:${toPosix(relative(workspace, full))}`,
            source: 'generated',
            path: toPosix(relative(workspace, full)),
            name: info.name,
            composer: info.composer,
            charter: info.charter,
            level: info.level,
            difficulty: null,
            duration: info.duration,
            notes: info.notes,
            lines: info.lines,
            split: '',
            audioAvailable: false,
            _audioPath: null,
            _abs: full,
            modifiedAt: stat.mtimeMs,
          })
        }
      }
      await walk(runsRoot, 0)

      async function walkPez(dir, depth) {
        if (depth > 7) return
        let entries
        try { entries = await fs.readdir(dir, { withFileTypes: true }) } catch { return }
        for (const entry of entries) {
          if (entry.name === '.git' || entry.name === 'node_modules' || entry.name === 'checkpoints') continue
          const full = join(dir, entry.name)
          if (entry.isDirectory()) {
            await walkPez(full, depth + 1)
            continue
          }
          if (!entry.isFile() || !/\.pez$/i.test(entry.name) || seen.has(full)) continue
          let stat
          try { stat = await fs.stat(full) } catch { continue }
          if (stat.size > PEZ_FILE_LIMIT_BYTES) continue
          seen.add(full)
          const item = makePezCatalogItem(full)
          if (item) charts.push(item)
        }
      }
      // BeatMorph writes packaged PEZ files to tests/e2e-val/outputs and
      // runs/**/exports; the legacy single JSON-in-.pez lives under
      // data/processed/charts and is intentionally skipped by the ZIP reader.
      await walkPez(join(workspace, 'tests', 'e2e-val', 'outputs'), 0)
      await walkPez(join(workspace, 'data', 'processed', 'charts'), 0)
      charts.sort((a, b) => {
        const order = { generated: 0, pez: 1, curated: 2 }
        if (a.source !== b.source) return (order[a.source] ?? 9) - (order[b.source] ?? 9)
        if (a.source === 'generated' || a.source === 'pez') {
          return ((b.modifiedAt || 0) - (a.modifiedAt || 0))
            || (a.name || '').localeCompare(b.name || '', 'zh-CN')
        }
        return a.name.localeCompare(b.name, 'zh-CN')
      })
      catalogCache = { charts, workspace, builtAt: Date.now() }
      catalogAt = Date.now()
      return catalogCache
    })().finally(() => { catalogPromise = null })
    return catalogPromise
  }

  function publicChart(item) {
    const { _abs, _audioPath, modifiedAt, ...rest } = item
    return rest
  }

  function findItemByPath(abs, charts) {
    return charts.find((it) => it._abs === abs) || null
  }

  async function closeSession(id) {
    const entry = sessions.get(id)
    if (!entry) return false
    sessions.delete(id)
    try { entry.child?.kill() } catch { /* already gone */ }
    try { await fs.rm(entry.stageDir, { recursive: true, force: true, maxRetries: 3 }) } catch { /* temp cleanup */ }
    return true
  }

  async function closeAllSessions() {
    for (const id of [...sessions.keys()]) await closeSession(id)
  }

  async function spawnEngine({ id, stageDir, readyFile, token, duration }) {
    const args = [
      '--dir', stageDir,
      '--assets', ENGINE_ASSETS,
      '--ready-file', readyFile,
      '--token', token,
      '--width', '960',
      '--height', '540',
      '--duration', String(duration),
    ]
    const child = spawn(ENGINE_EXE, args, {
      cwd: dirname(ENGINE_EXE),
      windowsHide: true,
      stdio: ['ignore', 'ignore', 'pipe'],
      env: { ...process.env, RUST_BACKTRACE: '1' },
    })
    let errTail = ''
    child.stderr?.on('data', (chunk) => {
      errTail = (errTail + chunk.toString('utf8')).slice(-6000)
    })
    child.on('error', (error) => { errTail = `${errTail}\n${error.stack || error.message}`.slice(-6000) })
    return { child, getErrTail: () => errTail }
  }

  async function waitForReady(readyFile, child, getErrTail) {
    const started = Date.now()
    let exitInfo = null
    child.once('exit', (code, signal) => { exitInfo = { code, signal } })
    while (Date.now() - started < READY_TIMEOUT_MS) {
      try {
        const text = await fs.readFile(readyFile, 'utf8')
        const value = JSON.parse(text)
        if (value && Number.isInteger(value.port)) return value
      } catch { /* not written yet */ }
      if (exitInfo) {
        throw new Error(`Phira 渲染器提前退出 (code=${exitInfo.code ?? '?'}): ${getErrTail().trim().slice(-900)}`)
      }
      await new Promise((r) => setTimeout(r, 100))
    }
    throw new Error(`Phira 渲染器启动超时：${getErrTail().trim().slice(-900) || 'no stderr'}`)
  }

  async function openSession(inputPath, charts) {
    if (typeof inputPath !== 'string' || !inputPath.trim()) throw new Error('缺少谱面路径')
    const abs = isAbsolute(inputPath) ? resolve(inputPath) : resolve(workspace, inputPath)
    if (!isInside(workspace, abs)) {
      throw new Error('只能打开当前工作区内的谱面文件')
    }
    let zip = null
    let stageDir = null
    try {
      let stat
      try { stat = await fs.stat(abs) } catch (error) { throw new Error(`无法读取谱面：${error.message}`) }
      if (!stat.isFile()) throw new Error('不是文件')
      if (stat.size > PEZ_FILE_LIMIT_BYTES) throw new Error(`谱面文件过大（上限 ${PEZ_FILE_LIMIT_BYTES / 1024 / 1024} MB）`)

      const zipMode = looksLikeZip(await readMagic(abs))
      let rawText = ''
      let chart
      let infoYamlText = ''
      let packageInfo = null
      let packageFiles = 0
      if (zipMode) {
        zip = new ZipArchive(abs)
        if (!zip.has('info.yml')) throw new Error('PEZ 缺少根级 info.yml')
        infoYamlText = zip.read('info.yml', { maxBytes: 1024 * 1024 }).toString('utf8').replace(/^\uFEFF/, '')
        packageInfo = normalizedPezInfo(parseInfoYaml(infoYamlText), basename(abs).replace(/\.pez$/i, ''))
        packageFiles = zip.entries.size
        if (!packageInfo.chart) throw new Error('info.yml 缺少 chart 字段')
        if (!zip.has(packageInfo.chart)) {
          throw new Error(`info.yml.chart=${JSON.stringify(packageInfo.chart)} 不在 PEZ 包内；包内条目：${zip.names().join(', ')}`)
        }
        rawText = zip.read(packageInfo.chart).toString('utf8').replace(/^\uFEFF/, '')
        try { chart = JSON.parse(rawText) } catch (error) {
          throw new Error(`PEZ 内谱面 ${packageInfo.chart} 不是有效 JSON：${error.message}`)
        }
      } else {
        try { rawText = (await fs.readFile(abs, 'utf8')).replace(/^\uFEFF/, '') } catch (error) {
          throw new Error(`无法读取谱面：${error.message}`)
        }
        if (rawText.length > 80 * 1024 * 1024) throw new Error('谱面文件过大（上限 80 MB）')
        try { chart = JSON.parse(rawText) } catch (error) {
          const hint = extname(abs).toLowerCase() === '.pez' ? 'PEZ 不是有效的 ZIP 压缩包，也不是 JSON 谱面：' : '不是有效的 JSON：'
          throw new Error(`${hint}${error.message}`)
        }
      }
      if (!chart || !Array.isArray(chart.judgeLineList)) {
        throw new Error('不是可识别的 RPEJSON：缺少 judgeLineList')
      }
      if (chart.META == null) chart.META = {}
      if (typeof chart.META.offset !== 'number') chart.META.offset = 0
      for (const line of chart.judgeLineList) {
        if (line && typeof line === 'object' && !line.Texture) line.Texture = 'line.png'
      }
      if (zip) {
        let extractedBytes = 0
        for (const entry of zip.entries.values()) {
          extractedBytes += entry.uncompressedSize
          if (extractedBytes > 512 * 1024 * 1024) throw new Error('PEZ 解压后体积过大（上限 512 MB）')
        }
      }

      await closeAllSessions()
      const id = randomBytes(8).toString('hex')
      await fs.mkdir(RUNTIME_ROOT, { recursive: true })
      stageDir = join(RUNTIME_ROOT, id)
      const readyFile = join(stageDir, 'ready.json')
      const token = randomBytes(18).toString('hex')
      await fs.mkdir(stageDir, { recursive: true })
      const sourceDir = dirname(abs)
      let audioPath = null
      let audioMime = null
      let audioAvailable = false

      if (zip) {
        // Extract every (already traversal-checked) entry so the package's
        // own chart, illustration, textures, extra.json and audio are used by
        // prpr exactly as they are packed.
        for (const entry of zip.entries.values()) {
          const target = safeStagePath(stageDir, entry.name)
          if (!target) throw new Error(`PEZ 条目路径不安全：${entry.name}`)
          await fs.mkdir(dirname(target), { recursive: true })
          await fs.writeFile(target, zip.read(entry.name))
        }
        // info.yml is authoritative for metadata, filenames and offset.  Keep
        // its original text, only attaching silent placeholder audio if the
        // package omitted (or failed to include) its declared music.
        let stagedInfoYaml = infoYamlText
        const declaredMusic = packageInfo.music
        const musicTarget = declaredMusic ? safeStagePath(stageDir, declaredMusic) : null
        if (declaredMusic && !musicTarget) throw new Error('info.yml.music 路径不安全')
        if (declaredMusic && existsSync(musicTarget)) {
          audioPath = musicTarget
          audioMime = mimeForAudio(declaredMusic)
          audioAvailable = true
        } else {
          const placeholderName = 'preview-placeholder.wav'
          const placeholder = safeStagePath(stageDir, placeholderName)
          if (!placeholder) throw new Error('info.yml.music 路径不安全')
          await fs.mkdir(dirname(placeholder), { recursive: true })
          await fs.copyFile(join(ENGINE_ASSETS, 'silence.wav'), placeholder)
          stagedInfoYaml = setInfoScalar(stagedInfoYaml, 'music', placeholderName)
          audioPath = null
          audioAvailable = false
        }
        await fs.writeFile(join(stageDir, 'info.yml'), stagedInfoYaml, 'utf8')
        // Store our normalized in-memory chart (META defaults + non-empty
        // Texture fields) back at the path info.yml names.
        const chartTarget = safeStagePath(stageDir, packageInfo.chart)
        if (!chartTarget) throw new Error('info.yml.chart 路径不安全')
        await fs.writeFile(chartTarget, JSON.stringify(chart), 'utf8')
        for (const line of chart.judgeLineList) {
          const texture = typeof line?.Texture === 'string' ? line.Texture : ''
          if (!texture || texture === 'line.png' || texture === 'line') continue
          const target = safeStagePath(stageDir, texture)
          if (!target) continue
          if (!existsSync(target)) {
            await fs.mkdir(dirname(target), { recursive: true })
            await fs.writeFile(target, TRANSPARENT_PNG)
          }
        }
      } else {
        await fs.writeFile(join(stageDir, 'chart.json'), JSON.stringify(chart), 'utf8')
        await fs.copyFile(join(ENGINE_ASSETS, 'abstract.jpg'), join(stageDir, 'background.png'))
        await fs.copyFile(join(ENGINE_ASSETS, 'silence.wav'), join(stageDir, 'audio.wav'))
        // Ensure every non-default judge-line texture exists in the staging
        // area.  Missing textures become transparent placeholders instead of
        // aborting the whole preview.
        for (const line of chart.judgeLineList) {
          const texture = typeof line?.Texture === 'string' ? line.Texture : ''
          if (!texture || texture === 'line.png' || texture === 'line') continue
          const target = safeStagePath(stageDir, texture)
          if (!target) continue
          await fs.mkdir(dirname(target), { recursive: true })
          const source = resolve(sourceDir, texture)
          if (isInside(sourceDir, source) && existsSync(source)) {
            await fs.copyFile(source, target)
          } else {
            await fs.writeFile(target, TRANSPARENT_PNG)
          }
        }
        try {
          const extra = join(sourceDir, 'extra.json')
          if (existsSync(extra)) await fs.copyFile(extra, join(stageDir, 'extra.json'))
        } catch { /* optional */ }
      }
      // Always available as a last-resort to prpr if the staged music cannot
      // be decoded; the engine reports audioFallback so the badge stays honest.
      await fs.copyFile(join(ENGINE_ASSETS, 'silence.wav'), join(stageDir, '__phira_preview_silence.wav'))

      const infoFromPath = findItemByPath(abs, charts)
      const analysis = analyzeChart(chart)
      if (!zipMode) {
        audioPath = infoFromPath?._audioPath || null
        if (!audioPath) {
          // A path-opened chart that is part of a curated index but was not in
          // the current cache still gets audio through a metadata lookup.
          const maybe = charts.find((it) => it._abs === abs)
          if (maybe?._audioPath) audioPath = maybe._audioPath
        }
        audioMime = audioPath ? mimeForAudio(audioPath) : null
        audioAvailable = Boolean(audioPath && existsSync(audioPath))
      }
      const duration = clampNumber(infoFromPath?.duration, 0) || analysis.duration

      const { child, getErrTail } = await spawnEngine({ id, stageDir, readyFile, token, duration })
      let ready
      try {
        ready = await waitForReady(readyFile, child, getErrTail)
      } catch (error) {
        try { child.kill() } catch { /* noop */ }
        throw error
      }
      child.once('exit', () => {
        if (sessions.get(id)?.child === child) sessions.delete(id)
        // Covers an unexpected renderer exit (and is harmless when closeSession
        // already removed the staging directory).
        void fs.rm(stageDir, { recursive: true, force: true, maxRetries: 2 }).catch(() => {})
      })
      if (ready.audioFallback === true) {
        audioAvailable = false
        audioMime = null
        audioPath = null
        log(`audio fallback for ${toPosix(relative(workspace, abs))}`)
      }
      const entry = {
        id, child, stageDir, token, abs, chart, rawText, audioPath, ready,
        audioMime, format: zipMode ? 'pez' : 'chart',
        createdAt: Date.now(),
      }
      sessions.set(id, entry)
      log(`open ${toPosix(relative(workspace, abs))} on port ${ready.port}`)
      return {
        id,
        token,
        base: `http://127.0.0.1:${ready.port}`,
        width: ready.width,
        height: ready.height,
        duration: ready.duration,
        name: ready.name || packageInfo?.name || analysis.name,
        level: ready.level || packageInfo?.level || analysis.level,
        charter: ready.charter ?? packageInfo?.charter ?? analysis.charter ?? '',
        composer: ready.composer ?? packageInfo?.composer ?? analysis.composer ?? '',
        lines: ready.lines,
        notes: ready.notes,
        holds: ready.holds ?? 0,
        fakes: ready.fakes ?? 0,
        offset: clampNumber(ready.offset, clampNumber(chart.META?.offset) / 1000 + clampNumber(packageInfo?.offset)),
        path: toPosix(relative(workspace, abs)),
        format: zipMode ? 'pez' : 'chart',
        gpu: ready.gpu || null,
        packageFiles: zipMode ? packageFiles : undefined,
        audioAvailable,
        audioMime: audioAvailable ? audioMime : null,
        audioSha1: infoFromPath?.audioSha1 || null,
        title: ready.name || packageInfo?.name || analysis.name,
        renderer: 'prpr (Phira)',
      }
    } catch (error) {
      if (stageDir) {
        try { await fs.rm(stageDir, { recursive: true, force: true }) } catch { /* noop */ }
      }
      throw error
    } finally {
      try { zip?.close() } catch { /* noop */ }
    }
  }

  async function handler(req, res) {
    req.on('error', () => {})
    res.on('error', () => {})
    if (req.method === 'OPTIONS') {
      res.statusCode = 204
      res.setHeader('Allow', 'POST, OPTIONS')
      res.end()
      return
    }
    if (req.method !== 'POST') {
      res.setHeader('Allow', 'POST, OPTIONS')
      sendJson(res, 405, { ok: false, error: '只支持 POST' })
      return
    }
    let body
    try { body = await readJsonBody(req) } catch (error) {
      sendJson(res, 400, { ok: false, error: error.message })
      return
    }
    const action = body.action
    try {
      if (action === 'list') {
        const force = body.refresh === true
        const cat = await buildCatalog(force)
        sendJson(res, 200, {
          ok: true,
          workspace: cat.workspace,
          charts: cat.charts.map(publicChart),
          counts: {
            curated: cat.charts.filter((it) => it.source === 'curated').length,
            generated: cat.charts.filter((it) => it.source === 'generated').length,
            pez: cat.charts.filter((it) => it.source === 'pez').length,
          },
          builtAt: cat.builtAt,
        })
        return
      }
      if (action === 'open') {
        const cat = await buildCatalog(false)
        const session = await openSession(body.path, cat.charts)
        sendJson(res, 200, { ok: true, session })
        return
      }
      if (action === 'chart') {
        const entry = sessions.get(String(body.sessionId || ''))
        if (!entry) throw new Error('预览会话已结束，请重新打开谱面')
        // Send the overlay object, not a double-encoded string: the chart JSON
        // can be several MB and this keeps the response compact.
        const chartBody = Buffer.from(JSON.stringify({ ok: true, chart: entry.chart }), 'utf8')
        res.statusCode = 200
        res.setHeader('Content-Type', 'application/json; charset=utf-8')
        res.setHeader('Cache-Control', 'no-store')
        res.setHeader('Content-Length', chartBody.length)
        res.end(chartBody)
        return
      }
      if (action === 'audio') {
        const entry = sessions.get(String(body.sessionId || ''))
        if (!entry) throw new Error('预览会话已结束，请重新打开谱面')
        if (!entry.audioPath || !existsSync(entry.audioPath)) {
          sendJson(res, 404, { ok: false, error: '该谱面没有关联音频' })
          return
        }
        const audio = await fs.readFile(entry.audioPath)
        res.statusCode = 200
        res.setHeader('Content-Type', mimeForAudio(entry.audioPath))
        res.setHeader('Cache-Control', 'no-store')
        res.setHeader('Content-Length', audio.length)
        res.end(audio)
        return
      }
      if (action === 'status') {
        const entry = sessions.get(String(body.sessionId || ''))
        sendJson(res, 200, { ok: true, alive: Boolean(entry) })
        return
      }
      if (action === 'close') {
        const closed = await closeSession(String(body.sessionId || ''))
        sendJson(res, 200, { ok: true, closed })
        return
      }
      sendJson(res, 400, { ok: false, error: `未知操作：${String(action)}` })
    } catch (error) {
      logWarn('api failed:', error?.stack || error?.message || String(error))
      sendJson(res, 500, { ok: false, error: error?.message || String(error) })
    }
  }

  ctx.effect(() => webServer.register({ kind: 'exact', path: API_PATH, handler }), 'phira-preview: api')
  ctx.effect(() => () => { void closeAllSessions() }, 'phira-preview: sessions')
}
