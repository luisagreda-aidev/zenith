const SHELL_CACHE = 'zenith-medfound-shell-v5';
const MODEL_CACHE_PREFIX = 'zenith-medfound-onnx-';

self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(SHELL_CACHE).then((cache) =>
      cache.addAll(['./', './index.html', './manifest.webmanifest', './samples/manifest.json']).catch(() => {})
    )
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== SHELL_CACHE && !k.startsWith(MODEL_CACHE_PREFIX))
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  // Let the inference worker manage Hugging Face & large ONNX caching directly, and stream APKs directly
  if (
    url.hostname === 'huggingface.co' ||
    url.pathname.endsWith('.onnx') ||
    url.pathname.endsWith('.apk')
  ) {
    return;
  }
  if (url.origin !== self.location.origin) return;

  // Immutable static binaries/images: Cache-First for instant offline speed
  const isImmutableAsset =
    url.pathname.includes('/ort/') ||
    url.pathname.includes('/samples/') && url.pathname.endsWith('.png');

  if (isImmutableAsset) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((resp) => {
          if (resp && resp.status === 200 && resp.type === 'basic') {
            const clone = resp.clone();
            caches.open(SHELL_CACHE).then((c) => c.put(req, clone)).catch(() => {});
          }
          return resp;
        });
      })
    );
    return;
  }

  // App shell (HTML, JS, CSS, SVG, JSON): Network-First (bypassing HTTP cache on navigations) with Offline Fallback
  const netReq =
    req.mode === 'navigate' || url.pathname === '/' || url.pathname.endsWith('/index.html')
      ? new Request(req, { cache: 'no-store' })
      : req;

  event.respondWith(
    fetch(netReq)
      .then((resp) => {
        if (resp && resp.status === 200 && resp.type === 'basic') {
          const clone = resp.clone();
          caches.open(SHELL_CACHE).then((c) => c.put(req, clone)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(req).then((cached) => cached || Response.error()))
  );
});
