// Video Studio background removal: U2-Net (u2netp, Apache-2.0, from danielgatis/rembg) running in the browser with ONNX Runtime Web.
import * as ort from './ort.wasm.min.mjs';
const base = new URL('./', import.meta.url).href;
ort.env.wasm.wasmPaths = base + ''; ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
let sess = null, loading = null;
const B64 = new Uint8Array(256); { const a='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'; for (let i=0;i<64;i++) B64[a.charCodeAt(i)] = i; }
function fromB64(bytes, size){const out=new Uint8Array(size);let o=0,i=0;const n=bytes.length;while(i+3<n&&o<size){const v=(B64[bytes[i]]<<18)|(B64[bytes[i+1]]<<12)|(B64[bytes[i+2]]<<6)|B64[bytes[i+3]];out[o++]=v>>16;if(o<size)out[o++]=(v>>8)&255;if(o<size)out[o++]=v&255;i+=4}return out}
async function init() {
  if (sess) return; if (!loading) loading = (async () => {
    if (!ort.env.wasm.wasmBinary) { const tm = await (await fetch(base + 'meta.json')).json(); const b = new Uint8Array(await (await fetch(base + 'ortwasm.txt')).arrayBuffer()); ort.env.wasm.wasmBinary = await new Response(new Blob([fromB64(b, tm.ortwasm)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(); }
    let b = null, cache = null; const url = base + 'seg-u2netp.bin';
    try { cache = await caches.open('video-studio-seg-v1'); const hit = await cache.match(url); if (hit) b = new Uint8Array(await hit.arrayBuffer()); } catch (e) { cache = null; }
    if (!b || b.length < 1e6) { const r = await fetch(url); if (!r.ok) throw new Error('Could not load the cut-out model (' + r.status + ')'); b = new Uint8Array(await r.arrayBuffer()); if (cache) try { await cache.put(url, new Response(b.slice(0))); } catch (e) {} }
    sess = await ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  })();
  try { await loading; } catch (e) { loading = null; throw e; }
}
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225], S = 320, N = S * S;
self.onmessage = async (e) => { const { id, px } = e.data;
  try { await init(); let mx = 1; for (let i = 0; i < N; i++) { const o = i * 4; mx = Math.max(mx, px[o], px[o + 1], px[o + 2]); }
    const x = new Float32Array(3 * N); for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) x[c * N + i] = (px[i * 4 + c] / mx - MEAN[c]) / STD[c];
    const r = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, S, S]) }); const d = r[sess.outputNames[0]].data;
    let lo = Infinity, hi = -Infinity; for (let i = 0; i < N; i++) { if (d[i] < lo) lo = d[i]; if (d[i] > hi) hi = d[i]; }
    const m = new Uint8Array(N), k = 255 / Math.max(1e-6, hi - lo); for (let i = 0; i < N; i++) m[i] = (d[i] - lo) * k;
    self.postMessage({ id, mask: m }, [m.buffer]);
  } catch (err) { self.postMessage({ id, error: err.message || String(err) }); }
};
