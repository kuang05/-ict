/* 禾医轻量离线外壳。只缓存同源、无敏感数据的静态页面，永不缓存问诊 API。 */
'use strict';

const CACHE_PREFIX = 'heyi-shell-';
const CACHE_NAME = `${CACHE_PREFIX}2026-11-22-v1`;
const PRECACHE_URLS = ['/', '/app.webmanifest', '/static/heyi.svg'];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    await cache.addAll(PRECACHE_URLS);
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(key => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET' || request.mode !== 'navigate') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || url.pathname !== '/') return;

  event.respondWith((async () => {
    try {
      const response = await fetch(request);
      if (response.ok && response.type === 'basic') {
        const cache = await caches.open(CACHE_NAME);
        await cache.put('/', response.clone());
      }
      return response;
    } catch (_) {
      return (await caches.match('/')) || new Response(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>禾医 · 离线</title><main style="font:16px system-ui,sans-serif;max-width:34rem;margin:15vh auto;padding:1rem;color:#17391e"><h1>禾医当前离线</h1><p>问诊、照片识别和复诊对比需要连接禾医服务。请恢复网络后重新打开页面；系统不会在离线时生成诊断结果。</p></main></html>',
        { headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' } },
      );
    }
  })());
});
