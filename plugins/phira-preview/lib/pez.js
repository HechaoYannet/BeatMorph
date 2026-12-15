/**
 * Small, dependency-free ZIP reader used for packaged Phira `.pez` charts.
 *
 * A `.pez` is a ZIP with `info.yml` + chart + audio + illustration (+ optional
 * extra files) at its root.  This module only reads ZIP files; extraction and
 * path policy stay in index.js.  Supported compression methods: stored (0) and
 * deflate (8).  ZIP64 and multi-disk archives are rejected explicitly.
 */
import { closeSync, fstatSync, openSync, readSync } from 'node:fs'
import { crc32, inflateRawSync } from 'node:zlib'

const EOCD_SIG = 0x06054b50
const CENTRAL_SIG = 0x02014b50
const LOCAL_SIG = 0x04034b50
const MAX_EOCD_SEARCH = 65557
const MAX_ENTRY_BYTES = 256 * 1024 * 1024
const MAX_INFO_BYTES = 1024 * 1024

export class ZipError extends Error {}

function readExact(fd, length, position) {
  const buffer = Buffer.allocUnsafe(length)
  let offset = 0
  while (offset < length) {
    const count = readSync(fd, buffer, offset, length - offset, position + offset)
    if (count <= 0) throw new ZipError('PEZ 包意外截断')
    offset += count
  }
  return buffer
}

function decodeUtf8(bytes, flags) {
  if (flags & 0x800) return bytes.toString('utf8')
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return bytes.toString('latin1')
  }
}

function canonicalName(name) {
  return name.replace(/\\/g, '/').replace(/^\.\//, '')
}

function describePath(filePath) {
  return String(filePath)
}

export class ZipArchive {
  /**
   * @param {string} filePath
   */
  constructor(filePath) {
    this.filePath = filePath
    this.fd = openSync(filePath, 'r')
    this.closed = false
    this.entries = new Map()
    try {
      this.size = fstatSync(this.fd).size
      this._readDirectory()
    } catch (error) {
      this.close()
      if (error instanceof ZipError) throw error
      throw new ZipError(`无法读取 PEZ 包：${error.message}`)
    }
  }

  _readDirectory() {
    if (this.size < 22) throw new ZipError('PEZ 不是有效的 ZIP 包（文件过小）')
    const tailLength = Math.min(this.size, MAX_EOCD_SEARCH)
    const tailStart = this.size - tailLength
    const tail = readExact(this.fd, tailLength, tailStart)
    let eocd = -1
    for (let i = tailLength - 22; i >= 0; i -= 1) {
      if (tail.readUInt32LE(i) !== EOCD_SIG) continue
      const commentLength = tail.readUInt16LE(i + 20)
      if (i + 22 + commentLength === tailLength) {
        eocd = i
        break
      }
      if (eocd < 0) eocd = i
    }
    if (eocd < 0) throw new ZipError('PEZ 不是有效的 ZIP 包（找不到中央目录）')

    const diskNo = tail.readUInt16LE(eocd + 4)
    const centralDisk = tail.readUInt16LE(eocd + 6)
    const entriesOnDisk = tail.readUInt16LE(eocd + 8)
    const entriesTotal = tail.readUInt16LE(eocd + 10)
    const centralSize = tail.readUInt32LE(eocd + 12)
    const centralOffset = tail.readUInt32LE(eocd + 16)
    if (diskNo !== 0 || centralDisk !== 0 || entriesOnDisk !== entriesTotal) {
      throw new ZipError('不支持多卷 PEZ 包')
    }
    if (entriesTotal === 0xffff || centralSize === 0xffffffff || centralOffset === 0xffffffff) {
      throw new ZipError('暂不支持 ZIP64 格式的 PEZ 包')
    }
    if (centralOffset + centralSize > this.size) throw new ZipError('PEZ 中央目录超出文件范围')

    const central = readExact(this.fd, centralSize, centralOffset)
    let cursor = 0
    for (let i = 0; i < entriesTotal; i += 1) {
      if (cursor + 46 > central.length || central.readUInt32LE(cursor) !== CENTRAL_SIG) {
        throw new ZipError('PEZ 中央目录损坏')
      }
      const flags = central.readUInt16LE(cursor + 8)
      const method = central.readUInt16LE(cursor + 10)
      const entryCrc = central.readUInt32LE(cursor + 16)
      const compressedSize = central.readUInt32LE(cursor + 20)
      const uncompressedSize = central.readUInt32LE(cursor + 24)
      const nameLength = central.readUInt16LE(cursor + 28)
      const extraLength = central.readUInt16LE(cursor + 30)
      const commentLength = central.readUInt16LE(cursor + 32)
      const localOffset = central.readUInt32LE(cursor + 42)
      const nameEnd = cursor + 46 + nameLength
      if (nameEnd + extraLength + commentLength > central.length) throw new ZipError('PEZ 中央目录条目越界')
      const rawName = decodeUtf8(central.subarray(cursor + 46, nameEnd), flags)
      const name = canonicalName(rawName)
      cursor = nameEnd + extraLength + commentLength
      if (rawName.endsWith('/') || name.endsWith('/')) continue
      if (!name || name.startsWith('/') || /^[A-Za-z]:/.test(name) || name.split('/').includes('..')) {
        throw new ZipError(`PEZ 包含不安全的条目名：${JSON.stringify(rawName)}`)
      }
      if (this.entries.has(name)) throw new ZipError(`PEZ 包含重名条目：${name}`)
      if (uncompressedSize > MAX_ENTRY_BYTES) throw new ZipError(`PEZ 条目过大：${name}`)
      if (flags & 0x1) throw new ZipError(`PEZ 条目已加密，无法读取：${name}`)
      this.entries.set(name, {
        name, flags, method, crc: entryCrc, compressedSize, uncompressedSize, localOffset,
      })
    }
  }

  has(name) {
    return this.entries.has(canonicalName(name))
  }

  names() {
    return [...this.entries.keys()]
  }

  /**
   * @param {string} name
   * @param {{ maxBytes?: number }} [options]
   * @returns {Buffer}
   */
  read(name, options = {}) {
    const key = canonicalName(name)
    const entry = this.entries.get(key)
    if (!entry) throw new ZipError(`PEZ 中不存在条目：${name}`)
    const limit = Math.min(options.maxBytes ?? MAX_ENTRY_BYTES, MAX_ENTRY_BYTES)
    if (entry.uncompressedSize > limit) throw new ZipError(`PEZ 条目过大：${name}`)
    if (entry.method !== 0 && entry.method !== 8) throw new ZipError(`不支持 ZIP 压缩方式 ${entry.method}：${name}`)

    const local = readExact(this.fd, 30, entry.localOffset)
    if (local.readUInt32LE(0) !== LOCAL_SIG) throw new ZipError(`PEZ 本地文件头损坏：${name}`)
    const localNameLength = local.readUInt16LE(26)
    const localExtraLength = local.readUInt16LE(28)
    const dataOffset = entry.localOffset + 30 + localNameLength + localExtraLength
    if (dataOffset + entry.compressedSize > this.size) throw new ZipError(`PEZ 压缩数据越界：${name}`)
    const compressed = readExact(this.fd, entry.compressedSize, dataOffset)

    let bytes
    try {
      if (entry.method === 0) {
        bytes = compressed
      } else {
        bytes = inflateRawSync(compressed, { maxOutputLength: Math.max(1, entry.uncompressedSize) })
      }
    } catch (error) {
      throw new ZipError(`PEZ 条目解压失败（${name}）：${error.message}`)
    }
    if (bytes.length !== entry.uncompressedSize) throw new ZipError(`PEZ 条目大小不符：${name}`)
    if (crc32(bytes) !== entry.crc) throw new ZipError(`PEZ 条目 CRC 校验失败：${name}`)
    return bytes
  }

  close() {
    if (this.closed) return
    this.closed = true
    try { closeSync(this.fd) } catch { /* noop */ }
  }
}

/** Read just `info.yml` from a pez; used by the catalogue walk. */
export function readPezInfo(filePath) {
  const archive = new ZipArchive(filePath)
  try {
    if (!archive.has('info.yml')) throw new ZipError('PEZ 缺少根级 info.yml')
    const text = archive.read('info.yml', { maxBytes: MAX_INFO_BYTES }).toString('utf8').replace(/^\uFEFF/, '')
    return { info: parseInfoYaml(text), infoText: text, entries: archive.names() }
  } finally {
    archive.close()
  }
}

function stripComment(value) {
  let single = false
  let double = false
  let escaped = false
  for (let i = 0; i < value.length; i += 1) {
    const ch = value[i]
    if (double) {
      if (escaped) escaped = false
      else if (ch === '\\') escaped = true
      else if (ch === '"') double = false
    } else if (single) {
      if (ch === "'" && value[i + 1] === "'") i += 1
      else if (ch === "'") single = false
    } else if (ch === '"') double = true
    else if (ch === "'") single = true
    else if (ch === '#' && (i === 0 || /\s/.test(value[i - 1]))) return value.slice(0, i).trimEnd()
  }
  return value.trimEnd()
}

function parseYamlScalar(raw) {
  const value = raw.trim()
  if (value === '' || value === '~' || /^(null|Null|NULL)$/.test(value)) return null
  if (/^(true|True|TRUE)$/.test(value)) return true
  if (/^(false|False|FALSE)$/.test(value)) return false
  if (value.startsWith('"') && value.endsWith('"')) {
    try { return JSON.parse(value) } catch { return value.slice(1, -1) }
  }
  if (value.startsWith("'") && value.endsWith("'")) return value.slice(1, -1).replace(/''/g, "'")
  if (/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/.test(value)) {
    const number = Number(value)
    if (Number.isFinite(number)) return number
  }
  if (value.startsWith('[') && value.endsWith(']')) {
    const inner = value.slice(1, -1).trim()
    if (!inner) return []
    // The fields we consume are scalar/list-of-scalars.  A conservative split
    // is enough for the common `tags: [a, b]` form.
    return inner.split(',').map((part) => parseYamlScalar(part.trim()))
  }
  if (value.startsWith('{') && value.endsWith('}')) {
    try { return JSON.parse(value) } catch { return value }
  }
  return value
}

/**
 * Read the top-level scalar fields of a Phira `info.yml`.
 *
 * We do not need a general YAML implementation: ChartInfo is a flat map with
 * scalar/list values.  Nested/list/block continuation lines are ignored here;
 * the Rust engine parses the original YAML in full with serde_yaml.
 * @param {string} text
 */
export function parseInfoYaml(text) {
  /** @type {Record<string, any>} */
  const out = {}
  let blockKey = null
  let blockIndent = 0
  let blockLines = []
  const flushBlock = () => {
    if (blockKey != null) out[blockKey] = blockLines.join('\n')
    blockKey = null
    blockLines = []
  }
  for (const rawLine of String(text || '').split(/\r?\n/)) {
    const line = rawLine.replace(/\t/g, '  ')
    if (blockKey != null) {
      if (line.trim() === '' || line.match(/^\s+/)) {
        const indent = (line.match(/^ */) || [''])[0].length
        if (blockIndent === 0) blockIndent = indent
        blockLines.push(line.slice(Math.min(blockIndent, indent)))
        continue
      }
      flushBlock()
    }
    if (!line.trim() || /^\s/.test(line) || line.trimStart().startsWith('- ')) continue
    const match = /^([A-Za-z0-9_][A-Za-z0-9_-]*)\s*:(?:\s*(.*))?$/.exec(line)
    if (!match) continue
    const key = match[1]
    const rest = stripComment(match[2] ?? '').trim()
    if (rest === '|' || rest === '>' || rest === '|-' || rest === '>-' || rest === '|+' || rest === '>+') {
      blockKey = key
      blockIndent = 0
      blockLines = []
      continue
    }
    out[key] = parseYamlScalar(rest)
  }
  flushBlock()
  return out
}

/**
 * Rewrite one top-level scalar in an info.yml while preserving all other
 * fields as text.  Used only to attach BeatMorph's silent placeholder audio to
 * a pez that omits its music entry.
 */
export function setInfoScalar(text, key, value) {
  const line = `${key}: ${JSON.stringify(value)}`
  const pattern = new RegExp(`^${key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*:.*$`, 'm')
  if (pattern.test(text)) return text.replace(pattern, line)
  return `${text.replace(/\s*$/, '')}\n${line}\n`
}

/** Fields the host needs when presenting and staging a pez package. */
export function normalizedPezInfo(info, fallbackName = 'Untitled') {
  const text = (value) => value == null ? '' : String(value)
  const number = (value, fallback = 0) => typeof value === 'number' && Number.isFinite(value) ? value : fallback
  return {
    name: text(info.name) || fallbackName,
    composer: text(info.composer),
    charter: text(info.charter),
    illustrator: text(info.illustrator),
    level: text(info.level),
    difficulty: info.difficulty == null ? null : number(info.difficulty, null),
    chart: text(info.chart) || 'chart.json',
    music: text(info.music),
    illustration: text(info.illustration),
    offset: number(info.offset, 0),
    aspectRatio: info.aspectRatio == null ? null : number(info.aspectRatio, 16 / 9),
    previewStart: info.previewStart == null ? null : number(info.previewStart, 0),
    previewEnd: info.previewEnd == null ? null : number(info.previewEnd, 0),
    raw: info,
  }
}
