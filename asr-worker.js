// Video Studio auto captions: Zipformer transducer (GigaSpeech, Apache-2.0, from k2-fsa/sherpa-onnx) running in the browser with ONNX Runtime Web.
import * as ort from './ort.wasm.min.mjs';
const base = new URL('./', import.meta.url).href;
ort.env.wasm.wasmPaths = base; ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
const post = (m) => self.postMessage(m);
let enc = null, dec = null, join = null, toks = null, loading = null;

// ---- Kaldi-compatible 80-bin log-mel filterbank (checked against kaldi-native-fbank) ----
function makeFbank(){const SR=16000,FL=400,FS=160,NF=512,NB=80,mel=f=>1127*Math.log(1+f/700);
  const win=new Float32Array(FL);for(let i=0;i<FL;i++)win[i]=Math.pow(0.5-0.5*Math.cos(2*Math.PI*i/(FL-1)),0.85);
  const lo=mel(20),hi=mel(SR/2-400),d=(hi-lo)/(NB+1),bw=SR/NF,W=[];
  for(let b=0;b<NB;b++){const l=lo+b*d,c=l+d,r=c+d,w=new Float32Array(NF/2);let s=-1,e=-1;for(let i=0;i<NF/2;i++){const m=mel(bw*i);if(m>l&&m<r){w[i]=m<=c?(m-l)/(c-l):(r-m)/(r-c);if(s<0)s=i;e=i}}W.push([s,e,w])}
  const lev=Math.log2(NF),rev=new Uint32Array(NF);for(let i=0;i<NF;i++){let x=i,y=0;for(let k=0;k<lev;k++){y=(y<<1)|(x&1);x>>=1}rev[i]=y}
  const cs=new Float64Array(NF/2),sn=new Float64Array(NF/2);for(let i=0;i<NF/2;i++){cs[i]=Math.cos(2*Math.PI*i/NF);sn[i]=-Math.sin(2*Math.PI*i/NF)}
  const re=new Float64Array(NF),im=new Float64Array(NF),fr=new Float64Array(FL),pw=new Float64Array(NF/2+1);
  return function(x){const N=x.length,T=Math.floor((N+FS/2)/FS),out=new Float32Array(T*NB);
    for(let t=0;t<T;t++){const st=t*FS+FS/2-FL/2;let mean=0;for(let i=0;i<FL;i++){let s=st+i;if(s<0)s=-s-1;else if(s>=N)s=2*N-1-s;s=Math.min(Math.max(s,0),N-1);fr[i]=x[s];mean+=fr[i]}mean/=FL;
      for(let i=0;i<FL;i++)fr[i]-=mean;for(let i=FL-1;i>0;i--)fr[i]-=0.97*fr[i-1];fr[0]-=0.97*fr[0];
      re.fill(0);im.fill(0);for(let i=0;i<FL;i++)re[rev[i]]=fr[i]*win[i];
      for(let size=2;size<=NF;size<<=1){const h=size>>1,step=NF/size;for(let i=0;i<NF;i+=size)for(let j=0;j<h;j++){const k=j*step,a=i+j,b=a+h,tr=re[b]*cs[k]-im[b]*sn[k],ti=re[b]*sn[k]+im[b]*cs[k];re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti}}
      for(let i=0;i<=NF/2;i++)pw[i]=re[i]*re[i]+im[i]*im[i];
      for(let b=0;b<NB;b++){const[s,e,w]=W[b];let v=0;for(let i=s;i<=e;i++)v+=w[i]*pw[i];out[t*NB+b]=Math.log(Math.max(v,1.1920929e-7))}}
    return{data:out,frames:T}}}
const fbank = makeFbank();

// ---- loading (files are gzip, split into parts; kept in the browser cache after the first time) ----
const B64 = new Uint8Array(256); { const a='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'; for (let i=0;i<64;i++) B64[a.charCodeAt(i)] = i; }
function fromB64(bytes, size){const out=new Uint8Array(size);let o=0,i=0;const n=bytes.length;while(i+3<n&&o<size){const v=(B64[bytes[i]]<<18)|(B64[bytes[i+1]]<<12)|(B64[bytes[i+2]]<<6)|B64[bytes[i+3]];out[o++]=v>>16;if(o<size)out[o++]=(v>>8)&255;if(o<size)out[o++]=v&255;i+=4}return out}
const gunzip = async (u8) => new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
async function getModel(name, info, onBytes){
  const key = base + 'asr-cache/' + name; let cache = null;
  try { cache = await caches.open('video-studio-asr-v1'); const hit = await cache.match(key); if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); if (b.length === info.raw) { onBytes(info.gz); return b; } } } catch (e) { cache = null; }
  const gz = new Uint8Array(info.gz); let o = 0;
  for (const p of info.parts) { const res = await fetch(base + p); if (!res.ok) throw new Error('Could not load ' + p + ' (' + res.status + ')'); const r = res.body.getReader();
    for (;;) { const { done, value } = await r.read(); if (done) break; gz.set(value, o); o += value.length; onBytes(value.length); } }
  const raw = await gunzip(gz.subarray(0, o)); if (raw.length !== info.raw) throw new Error('The speech model file ' + name + ' looks incomplete. Re-upload it.');
  if (cache) { try { await cache.put(key, new Response(raw.slice(0))); } catch (e) {} }
  return raw;
}
async function init(){
  if (enc) return; if (loading) return loading;
  loading = (async () => {
    const meta = await (await fetch(base + 'asr.json')).json(), tm = await (await fetch(base + 'meta.json')).json();
    if (!ort.env.wasm.wasmBinary) { const r = await fetch(base + 'ortwasm.txt'); const b = new Uint8Array(await r.arrayBuffer()); ort.env.wasm.wasmBinary = (await gunzip(fromB64(b, tm.ortwasm))).buffer; }
    const total = meta.encoder.gz + meta.decoder.gz + meta.joiner.gz; let got = 0; const onB = (n) => { got += n; post({ type: 'progress', stage: 'download', p: Math.min(1, got / total) }); };
    const eb = await getModel('encoder', meta.encoder, onB), db = await getModel('decoder', meta.decoder, onB), jb = await getModel('joiner', meta.joiner, onB);
    post({ type: 'progress', stage: 'start' });
    const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    enc = await ort.InferenceSession.create(eb, opt); dec = await ort.InferenceSession.create(db, opt); join = await ort.InferenceSession.create(jb, opt);
    toks = (await (await fetch(base + meta.tokens)).text()).split('\n').filter(Boolean).map(l => { const i = l.lastIndexOf(' '); return l.slice(0, i); });
  })();
  try { await loading; } catch (e) { loading = null; enc = null; throw e; }
}
// split long audio at quiet moments so each piece is at most ~25 s
function pieces(x){const SR=16000,MAX=25*SR,MIN=12*SR,out=[];let s=0;
  while(x.length-s>MAX){let best=s+MAX,bv=Infinity;for(let p=s+MIN;p<s+MAX;p+=SR/10){let e=0;for(let i=p;i<p+SR/10&&i<x.length;i++)e+=x[i]*x[i];if(e<bv){bv=e;best=p+SR/20}}out.push([s,best]);s=best}
  out.push([s,x.length]);return out}
async function decodeOut(y1, y2){ const y = new ort.Tensor('int64', BigInt64Array.from([BigInt(y1), BigInt(y2)]), [1, 2]); return (await dec.run({ y })).decoder_out; }
async function transcribe(x){
  const words = []; const P = pieces(x); let done = 0;
  for (const [a, b] of P) {
    const seg = x.subarray(a, b); if (seg.length < 1600) continue; const f = fbank(seg);
    const r = await enc.run({ x: new ort.Tensor('float32', f.data, [1, f.frames, 80]), x_lens: new ort.Tensor('int64', BigInt64Array.from([BigInt(f.frames)]), [1]) });
    const eo = r.encoder_out.data, n = Number(r.encoder_out_lens.data[0]), D = 512; let c1 = 0, c2 = 0, dout = await decodeOut(0, 0);
    for (let t = 0; t < n; t++) {
      const lg = (await join.run({ encoder_out: new ort.Tensor('float32', eo.slice(t * D, (t + 1) * D), [1, D]), decoder_out: dout })).logit.data;
      let m = 0, mv = -Infinity; for (let i = 0; i < lg.length; i++) if (lg[i] > mv) { mv = lg[i]; m = i; }
      if (m !== 0 && m !== 2) { const tk = toks[m] || '', tt = a / 16000 + t * 0.04;
        if (tk.startsWith('\u2581') || !words.length) words.push({ w: tk.replace(/^\u2581/, ''), s: tt, e: tt + 0.3 }); else { const L = words[words.length - 1]; L.w += tk; L.e = tt + 0.3; }
        c1 = c2; c2 = m; dout = await decodeOut(c1, c2); }
      if ((t & 63) === 0) post({ type: 'progress', stage: 'listen', p: (done + (t / n) * (b - a)) / x.length });
    }
    done += b - a;
  }
  for (let i = 0; i < words.length - 1; i++) words[i].e = Math.min(Math.max(words[i].e, words[i].s + 0.15), words[i + 1].s);
  return words.filter(w => w.w);
}
self.onmessage = async (e) => { const m = e.data;
  try { if (m.type === 'run') { await init(); post({ type: 'progress', stage: 'listen', p: 0 }); const words = await transcribe(m.pcm); post({ type: 'done', id: m.id, words }); } }
  catch (err) { post({ type: 'error', id: m.id, message: err.message || String(err) }); }
};
