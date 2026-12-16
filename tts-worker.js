// Video Studio voice generator: Kokoro-82M (Apache-2.0) running in the browser with ONNX Runtime Web.
import * as ort from './ort.wasm.min.mjs';
import { phonemize } from './phonemizer.js';

const base = new URL('./', import.meta.url).href;
ort.env.wasm.wasmPaths = base;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const VROW = 510 * 256 * 4;
const SR = 24000;
let sess = null, sessQ = null, meta = null, tokIn = 'tokens', loading = null, loadingQ = null;
const voiceCache = new Map();

const post = (m) => self.postMessage(m);

// Binary files are stored as base64 text, because the host serves text but not raw binary files
const B64 = new Uint8Array(256); { const a = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'; for (let i = 0; i < 64; i++) B64[a.charCodeAt(i)] = i; }
function fromB64(bytes, size) {
  const out = new Uint8Array(size); let o = 0, i = 0; const n = bytes.length;
  while (i + 3 < n && o < size) { const a = B64[bytes[i]], b = B64[bytes[i + 1]], c = B64[bytes[i + 2]], d = B64[bytes[i + 3]]; const v = (a << 18) | (b << 12) | (c << 6) | d;
    out[o++] = v >> 16; if (o < size) out[o++] = (v >> 8) & 255; if (o < size) out[o++] = v & 255; i += 4; }
  return out;
}
async function getBytes(name, size, onBytes, noCache) {
  const url = base + name;
  let cache = null;
  if (!noCache) try { cache = await caches.open('video-studio-voice-v1'); const hit = await cache.match(url); if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); if (b.length === size) { onBytes(size); return b; } } } catch (e) { cache = null; }
  const res = await fetch(url);
  if (!res.ok) throw new Error('Could not load ' + name + ' (' + res.status + ')');
  const textLen = Math.ceil(size / 3) * 4, buf = new Uint8Array(textLen + 8); let got = 0;
  const reader = res.body.getReader();
  for (;;) { const { done, value } = await reader.read(); if (done) break; if (got + value.length > buf.length) throw new Error('Unexpected size for ' + name); buf.set(value, got); got += value.length; onBytes(value.length * size / textLen); }
  const bin = fromB64(buf.subarray(0, got), size);
  if (cache && !noCache) { try { await cache.put(url, new Response(bin.slice(0))); } catch (e) {} }
  return bin;
}

async function init() {
  if (sess) return;
  if (loading) return loading;
  loading = (async () => {
    if (!meta) meta = await (await fetch(base + 'meta.json')).json();
    const key = base + 'model-high.onnx';
    let model = null, cache = null;
    try { cache = await caches.open('video-studio-voice-v2'); const hit = await cache.match(key); if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); if (b.length === meta.modelSize) model = b; } } catch (e) { cache = null; }
    if (!model) {
      const parts = meta.models.high, total = parts.reduce((a, p) => a + p[1], 0);
      let got = 0; const tick = (n) => { got += n; post({ type: 'progress', stage: 'download', p: Math.min(1, got / total) }); };
      const bufs = [];
      for (const [n, sz] of parts) bufs.push(await getBytes(n, sz, tick, true));
      post({ type: 'progress', stage: 'unpack', p: 1 });
      // The model is stored gzip-compressed; unpack it in the browser
      const ds = new Blob(bufs).stream().pipeThrough(new DecompressionStream('gzip'));
      model = new Uint8Array(await new Response(ds).arrayBuffer());
      if (cache) { try { await cache.put(key, new Response(model.slice(0))); } catch (e) {} }
    }
    post({ type: 'progress', stage: 'start', p: 1 });
    // The speech engine's WebAssembly is stored gzip-compressed as text too
    const wz = await getBytes('ortwasm.txt', meta.ortwasm, () => {}, true);
    ort.env.wasm.wasmBinary = await new Response(new Blob([wz]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    sess = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    tokIn = sess.inputNames.includes('input_ids') ? 'input_ids' : 'tokens';
  })();
  try { await loading; } catch (e) { loading = null; throw e; }
}

async function voiceData(name) {
  if (!meta) meta = await (await fetch(base + 'meta.json')).json();
  if (!meta.voices.includes(name)) name = 'af_heart';
  if (!voiceCache.has(name)) { const b = await getBytes('voice-' + name + '.txt', VROW, () => {}); voiceCache.set(name, new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)); }
  return voiceCache.get(name);
}

function styleFor(v, n) {
  const row = Math.min(n, 510) - 1;
  return v.slice(row * 256, row * 256 + 256);
}

function trim(a) {
  // Trim leading and trailing silence (60 dB below peak, 512-sample frames)
  let peak = 0; for (let i = 0; i < a.length; i++) peak = Math.max(peak, Math.abs(a[i]));
  const thr = peak * 0.001, F = 512; let s = 0, e = a.length;
  for (let i = 0; i < a.length; i += F) { let m = 0; for (let j = i; j < Math.min(a.length, i + F); j++) m = Math.max(m, Math.abs(a[j])); if (m > thr) { s = Math.max(0, i - F); break; } }
  for (let i = a.length - F; i > 0; i -= F) { let m = 0; for (let j = i; j < Math.min(a.length, i + F); j++) m = Math.max(m, Math.abs(a[j])); if (m > thr) { e = Math.min(a.length, i + 2 * F); break; } }
  return a.subarray(s, Math.max(s, e));
}

async function toPhonemes(text, lang) {
  // Phonemize between punctuation marks and put the marks back, as the model uses them for pauses and tone
  const segs = text.replace(/[“”]/g, '"').split(/([,.!?;:…—–]+|\s-\s)/);
  let ph = '';
  for (const seg of segs) {
    if (!seg) continue;
    if (/^([,.!?;:…—–]+|\s-\s)$/.test(seg)) { const m = seg.trim() === '-' ? ',' : seg.replace(/[—–]/g, ',').replace(/…/g, '...'); ph = ph.trimEnd() + m + ' '; continue; }
    if (!seg.trim()) continue;
    const out = await phonemize(seg, lang);
    ph += (Array.isArray(out) ? out.join(' ') : String(out)) + ' ';
  }
  ph = ph.replace(/\s+/g, ' ').trim();
  return [...ph].filter((c) => c in meta.vocab).join('');
}

function splitText(text) {
  const parts = [];
  for (const para of text.split(/\n+/)) {
    const ss = para.match(/[^.!?]+[.!?]*["”’)]*\s*/g) || [];
    for (const s of ss) if (s.trim()) parts.push(s.trim());
  }
  return parts;
}

async function synth({ id, text, voice, speed }) {
  await init();
  const vdata = await voiceData(voice);
  const lang = voice[0] === 'b' ? 'en-gb' : 'en-us';
  const sents = splitText(text);
  const pieces = [], timing = [];
  let t = 0;
  for (let i = 0; i < sents.length; i++) {
    post({ type: 'progress', stage: 'speak', p: i / sents.length, i: i + 1, n: sents.length });
    let ph = await toPhonemes(sents[i], lang);
    if (!ph) continue;
    const chunks = [];
    while (ph.length > 500) { let cut = ph.lastIndexOf(', ', 480); if (cut < 100) cut = ph.lastIndexOf(' ', 480); if (cut < 1) cut = 480; chunks.push(ph.slice(0, cut + 1)); ph = ph.slice(cut + 1).trim(); }
    chunks.push(ph);
    const start = t;
    for (let c = 0; c < chunks.length; c++) {
      const toks = [...chunks[c]].map((ch) => meta.vocab[ch]).filter((x) => x != null);
      if (!toks.length) continue;
      const ids = BigInt64Array.from([0, ...toks, 0].map(BigInt));
      const feeds = {};
      feeds[tokIn] = new ort.Tensor('int64', ids, [1, ids.length]);
      feeds.style = new ort.Tensor('float32', styleFor(vdata, toks.length), [1, 256]);
      feeds.speed = new ort.Tensor('float32', new Float32Array([speed || 1]), [1]);
      const res = await sess.run(feeds);
      const audio = trim(res[sess.outputNames[0]].data);
      pieces.push(audio.slice()); t += audio.length / SR;
      const last = c === chunks.length - 1;
      const pause = last ? (/[.!?]["”’)]*$/.test(sents[i]) ? 0.3 : 0.15) : 0.12;
      if (i < sents.length - 1 || !last) { pieces.push(new Float32Array(Math.round(pause * SR))); t += pause; }
    }
    timing.push({ text: sents[i], start, end: t });
  }
  const len = pieces.reduce((a, b) => a + b.length, 0);
  const pcm = new Float32Array(len); let o = 0;
  for (const p of pieces) { pcm.set(p, o); o += p.length; }
  post({ type: 'done', id, wav: wav(pcm), dur: len / SR, timing });
}

function wav(pcm) {
  const b = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(b);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); w(8, 'WAVE'); w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SR, true); v.setUint32(28, SR * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 32767, true);
  return b;
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') { await init(); post({ type: 'ready' }); }
    else if (m.type === 'synth') await synth(m);
  } catch (err) { post({ type: 'error', id: m.id, message: String(err && err.message || err) }); }
};
