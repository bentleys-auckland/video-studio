// Keeps the editor's own files available offline. The voice model is cached separately by tts-worker.js.
const CACHE='video-studio-app-v3';
const SHELL=['./','index.html','manifest.webmanifest','icon-192.png','icon-512.png','tts-worker.js','meta.json','phonemizer.js','ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ortwasm.txt'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(SHELL)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith('video-studio-app-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin||/hqz-|voice-|asr-/.test(u.pathname))return;
  // Network first so updates show straight away; the cached copy is used when offline
  e.respondWith(fetch(e.request).then(r=>{if(r.ok){const c=r.clone();caches.open(CACHE).then(x=>x.put(e.request,c))}return r}).catch(()=>caches.match(e.request)))});
