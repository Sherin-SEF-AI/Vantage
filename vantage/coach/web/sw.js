// The coach's service worker: the page's own files cached so the app opens offline (it then waits for the rig);
// the API is never cached. Network first, so a new server's page is picked up at once.
const CACHE = 'vantage-coach-v2';         // v2: the Stitched card (round 20)
const SHELL = ['/', '/index.html', '/app.css', '/app.js', '/manifest.webmanifest', '/icons/icon.svg', '/icons/mark.svg',
  '/icons/icon-192.png', '/icons/icon-512.png', '/fonts/IBMPlexSans-Regular.ttf', '/fonts/IBMPlexSans-Medium.ttf',
  '/fonts/IBMPlexSans-SemiBold.ttf', '/fonts/IBMPlexMono-Regular.ttf', '/fonts/IBMPlexMono-Medium.ttf'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.startsWith('/api/') || u.pathname === '/pair') return;
  e.respondWith(fetch(e.request).then((r) => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); }
    return r;
  }).catch(() => caches.match(e.request).then((r) => r || caches.match('/index.html'))));
});
