import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  AuthClientError,
  buildHttpErrorFromResponse,
  createMoonApiClient,
  isExplicitDevBypassEnabled,
  isPublicEndpoint,
  isPublishableClerkKey,
  sanitizeAuthErrorText,
} from './apiClient.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const APP_JSX_PATH = path.join(__dirname, 'App.jsx');

function mockJsonResponse(status, body = {}, headers = {}) {
  const hdrs = new Map(
    Object.entries({ 'content-type': 'application/json', ...headers }).map(([k, v]) => [k.toLowerCase(), v])
  );
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    headers: {
      get: (k) => hdrs.get(String(k).toLowerCase()) || null,
    },
    json: async () => body,
    text: async () => JSON.stringify(body),
  };
}

test('1. Protected API calls attach fresh Clerk Bearer JWT and omit spoofed X-User-Id', async () => {
  const recordedCalls = [];
  let tokenCounter = 0;

  const { apiFetch } = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({
      isLoaded: true,
      isSignedIn: true,
      getToken: async () => `jwt_header.payload_${++tokenCounter}.sig`,
    }),
    getLocation: () => ({ hostname: 'moon-ai.vercel.app' }),
    env: { DEV: false, PROD: true },
    fetchImpl: async (url, init) => {
      recordedCalls.push({ url, init });
      return mockJsonResponse(200, { ok: true });
    },
  });

  const protectedRoutes = [
    ['/api/chat', 'POST'],
    ['/api/chat/stream', 'POST'],
    ['/api/sessions', 'GET'],
    ['/api/sessions', 'POST'],
    ['/api/sessions/sess_1', 'GET'],
    ['/api/sessions/sess_1', 'DELETE'],
    ['/api/switch-model', 'POST'],
    ['/api/multimodal/dispatch', 'POST'],
    ['/api/document/generate', 'POST'],
    ['/api/document/parse', 'POST'],
    ['/api/web/read-url', 'POST'],
    ['/api/web/read-youtube', 'POST'],
    ['/api/web/search', 'POST'],
    ['/api/web/read-reddit', 'POST'],
    ['/api/memories', 'GET'],
    ['/api/memories', 'POST'],
    ['/api/memories/42', 'DELETE'],
    ['/api/learning-stats', 'GET'],
    ['/api/generate-image', 'POST'],
    ['/api/generate-video', 'POST'],
    ['/api/run-code', 'POST'],
    ['/api/sandbox/execute', 'POST'],
  ];

  for (const [idx, [route, method]] of protectedRoutes.entries()) {
    const res = await apiFetch(route, {
      method,
      headers: {
        'Content-Type': 'application/json',
        'X-User-Id': 'spoofed_attacker_id',
      },
    });
    assert.equal(res.status, 200);
    const call = recordedCalls[idx];
    assert.equal(call.url, route);
    assert.equal(call.init.method, method);
    assert.equal(call.init.credentials, 'include');
    assert.equal(call.init.headers.Authorization, `Bearer jwt_header.payload_${idx + 1}.sig`);
    assert.equal(call.init.headers['X-User-Id'], undefined);
  }
});

test('2. Missing token or publishable key does not call protected backend endpoints', async () => {
  const fetchCalls = [];
  const makeClient = (authState) =>
    createMoonApiClient({
      apiBase: 'https://moon-backend.example.com',
      getAuthState: () => authState,
      env: { DEV: false, PROD: true },
      fetchImpl: async (url, init) => {
        fetchCalls.push({ url, init });
        return mockJsonResponse(200, {});
      },
    });

  // Case A: Signed out user
  const signedOutClient = makeClient({ isLoaded: true, isSignedIn: false, getToken: async () => null });
  await assert.rejects(
    () => signedOutClient.apiFetch('/api/chat', { method: 'POST', body: '{}' }),
    (err) => err instanceof AuthClientError && err.code === 'AUTH_REQUIRED'
  );

  // Case B: Signed in, but getToken returns null/empty
  const emptyTokClient = makeClient({ isLoaded: true, isSignedIn: true, getToken: async () => '' });
  await assert.rejects(
    () => emptyTokClient.apiFetch('/api/sessions'),
    (err) => err instanceof AuthClientError && err.code === 'TOKEN_UNAVAILABLE'
  );

  // Case C: Signed in, but publishable key supplied instead of session JWT
  assert.equal(isPublishableClerkKey('pk_test_abc123'), true);
  assert.equal(isPublishableClerkKey('pk_live_xyz789'), true);
  const pkClient = makeClient({ isLoaded: true, isSignedIn: true, getToken: async () => 'pk_test_should_never_be_bearer' });
  await assert.rejects(
    () => pkClient.apiFetch('/api/web/read-url', { method: 'POST', body: '{}' }),
    (err) => err instanceof AuthClientError && err.code === 'TOKEN_UNAVAILABLE'
  );

  assert.equal(fetchCalls.length, 0, 'Protected endpoints must never be called when token is missing or invalid.');
});

test('3. Expired or failed token retrieval is handled cleanly with at most one refresh retry', async () => {
  // 3a. getToken throws error containing sensitive text
  let callsA = 0;
  const failingTokClient = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({
      isLoaded: true,
      isSignedIn: true,
      getToken: async () => {
        throw new Error('Token fetch failed for Bearer eyJhbGciOi.eyJzdWIiOiJ1In0.secret');
      },
    }),
    env: { DEV: false, PROD: true },
    fetchImpl: async () => {
      callsA += 1;
      return mockJsonResponse(200, {});
    },
  });

  await assert.rejects(
    () => failingTokClient.apiFetch('/api/chat', { method: 'POST', body: '{}' }),
    (err) => err instanceof AuthClientError && err.code === 'TOKEN_UNAVAILABLE' && !err.message.includes('secret')
  );
  assert.equal(callsA, 0);

  // 3b. Expired token gets 401 -> refreshes once with skipCache -> succeeds cleanly
  let getTokenCount = 0;
  const fetchAuthHeaders = [];
  const refreshingClient = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({
      isLoaded: true,
      isSignedIn: true,
      getToken: async (opts) => {
        getTokenCount += 1;
        return opts?.skipCache ? 'fresh.jwt.token' : 'expired.jwt.token';
      },
    }),
    env: { DEV: false, PROD: true },
    fetchImpl: async (_url, init) => {
      fetchAuthHeaders.push(init.headers.Authorization);
      if (init.headers.Authorization === 'Bearer expired.jwt.token') {
        return mockJsonResponse(401, { detail: 'JWT has expired.' });
      }
      return mockJsonResponse(200, { sessions: [] });
    },
  });

  const okRes = await refreshingClient.apiFetch('/api/sessions');
  assert.equal(okRes.status, 200);
  assert.deepEqual(fetchAuthHeaders, ['Bearer expired.jwt.token', 'Bearer fresh.jwt.token']);
  assert.equal(getTokenCount, 2);

  // 3c. Persistent 401 never triggers an infinite retry loop
  let loopGuardCount = 0;
  const always401Client = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({
      isLoaded: true,
      isSignedIn: true,
      getToken: async (opts) => (opts?.skipCache ? `retry_tok_${loopGuardCount}` : 'first_tok'),
    }),
    env: { DEV: false, PROD: true },
    fetchImpl: async () => {
      loopGuardCount += 1;
      return mockJsonResponse(401, { detail: 'JWT rejected.' });
    },
  });
  const failRes = await always401Client.apiFetch('/api/sessions');
  assert.equal(failRes.status, 401);
  assert.equal(loopGuardCount, 2, 'Must attempt at most 1 refresh retry and stop cleanly.');
  const authErr = await buildHttpErrorFromResponse(failRes);
  assert.equal(authErr.code, 'SESSION_EXPIRED');
});

test('4. Public health, models, dataset, and providers work without authentication', async () => {
  const seen = [];
  const { apiFetch } = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({ isLoaded: true, isSignedIn: false, getToken: async () => null }),
    getLocation: () => ({ hostname: 'localhost' }),
    env: { DEV: false, PROD: true },
    fetchImpl: async (url, init) => {
      seen.push({ url, headers: init.headers, method: init.method });
      return mockJsonResponse(200, { status: 'ok', model_status: 'MODEL_NOT_READY' });
    },
  });

  for (const pubPath of ['/api/health', '/api/model-info', '/api/models', '/api/dataset/progress', '/api/web/providers']) {
    assert.equal(isPublicEndpoint(pubPath, 'GET'), true);
    const res = await apiFetch(pubPath);
    assert.equal(res.status, 200);
  }
  assert.equal(seen.length, 5);
  for (const call of seen) {
    assert.equal(call.headers.Authorization, undefined);
  }

  // Non-GET to a public path fails closed as protected
  assert.equal(isPublicEndpoint('/api/health', 'POST'), false);
  await assert.rejects(() => apiFetch('/api/health', { method: 'POST' }), AuthClientError);
});

test('5. SSE streaming /api/chat/stream sends Authorization Bearer token, Accept header, and AbortSignal', async () => {
  let captured = null;
  const controller = new AbortController();
  const { apiFetch } = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({
      isLoaded: true,
      isSignedIn: true,
      getToken: async () => 'header.sse_user.sig',
    }),
    getLocation: () => ({ hostname: 'localhost' }),
    env: { DEV: false, PROD: true },
    fetchImpl: async (url, init) => {
      captured = { url, init };
      return mockJsonResponse(200, {}, { 'content-type': 'text/event-stream' });
    },
  });

  const streamRes = await apiFetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ message: 'Top India news today' }),
    signal: controller.signal,
  });
  assert.equal(streamRes.status, 200);
  assert.equal(captured.url, '/api/chat/stream');
  assert.equal(captured.init.method, 'POST');
  assert.equal(captured.init.headers.Authorization, 'Bearer header.sse_user.sig');
  assert.equal(captured.init.headers.Accept, 'text/event-stream');
  assert.equal(captured.init.signal, controller.signal);
});

test('6. Session requests derive identity strictly from JWT and never forward X-User-Id spoofing headers', async () => {
  let seenHeaders = null;
  let seenUrl = null;
  const { apiFetch } = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({
      isLoaded: true,
      isSignedIn: true,
      getToken: async () => 'jwt.sub_user_42.sig',
    }),
    getLocation: () => ({ hostname: '127.0.0.1' }),
    env: { DEV: false, PROD: true },
    fetchImpl: async (url, init) => {
      seenUrl = url;
      seenHeaders = init.headers;
      return mockJsonResponse(200, []);
    },
  });

  await apiFetch('/api/sessions', {
    headers: { 'X-User-Id': 'victim_user', 'x-user-id': 'victim_user_2' },
  });
  assert.equal(seenUrl, '/api/sessions');
  assert.equal(seenHeaders['X-User-Id'], undefined);
  assert.equal(seenHeaders['x-user-id'], undefined);
  assert.equal(seenHeaders.Authorization, 'Bearer jwt.sub_user_42.sig');
});

test('7. Guest mode cannot bypass production authentication even when bypass flags are attempted', async () => {
  assert.equal(isExplicitDevBypassEnabled({ DEV: false, PROD: true, VITE_DEV_AUTH_BYPASS: 'true' }), false);
  assert.equal(isExplicitDevBypassEnabled({ DEV: true, PROD: false, SPACE_ID: 'prem/moon', VITE_DEV_AUTH_BYPASS: 'true' }), false);
  assert.equal(isExplicitDevBypassEnabled({ DEV: true, PROD: false }), false);
  assert.equal(isExplicitDevBypassEnabled({ DEV: true, PROD: false, VITE_DEV_AUTH_BYPASS: 'true' }), true);

  let prodCalled = 0;
  const prodGuestClient = createMoonApiClient({
    apiBase: 'https://moon-backend.example.com',
    getAuthState: () => ({ isLoaded: true, isSignedIn: false, devBypass: true, getToken: async () => null }),
    env: { DEV: false, PROD: true, VITE_DEV_AUTH_BYPASS: 'true' },
    fetchImpl: async () => {
      prodCalled += 1;
      return mockJsonResponse(200, {});
    },
  });

  await assert.rejects(
    () => prodGuestClient.apiFetch('/api/chat', { method: 'POST', body: '{}' }),
    (err) => err instanceof AuthClientError && err.code === 'AUTH_REQUIRED'
  );
  assert.equal(prodCalled, 0);

  // Explicit local Vite DEV opt-in works only in development
  let devCalled = 0;
  const devClient = createMoonApiClient({
    apiBase: 'http://127.0.0.1:8000',
    getAuthState: () => ({ isLoaded: true, isSignedIn: false, devBypass: true, getToken: async () => null }),
    env: { DEV: true, PROD: false, VITE_DEV_AUTH_BYPASS: 'true' },
    fetchImpl: async () => {
      devCalled += 1;
      return mockJsonResponse(200, { reply: 'dev ok' });
    },
  });
  const devRes = await devClient.apiFetch('/api/chat', { method: 'POST', body: '{}' });
  assert.equal(devRes.status, 200);
  assert.equal(devCalled, 1);
});

test('8. App.jsx uses shared apiFetch helper across all protected endpoints without token leaks', () => {
  const jsx = fs.readFileSync(APP_JSX_PATH, 'utf-8');

  assert.match(jsx, /createMoonApiClient/);
  assert.match(jsx, /useAuth/);
  assert.doesNotMatch(jsx, /X-User-Id/);
  assert.doesNotMatch(jsx, /guest_user/);
  assert.doesNotMatch(jsx, /nanogpt_user_id/);
  assert.doesNotMatch(jsx, /http:\/\/localhost:8000\/api\/chat/);
  assert.doesNotMatch(jsx, /callGradioChatFn/);
  assert.doesNotMatch(jsx, /localStorage\.setItem\(['"][^'"]*token/i);

  // Every protected endpoint in App.jsx must route through apiFetch
  for (const endpoint of [
    '/api/chat/stream',
    '/api/chat',
    '/api/sessions',
    '/api/switch-model',
    '/api/multimodal/dispatch',
    '/api/document/generate',
    '/api/web/read-url',
    '/api/web/read-youtube',
  ]) {
    assert.ok(jsx.includes(endpoint), `Expected App.jsx to reference ${endpoint}`);
  }

  // Raw fetch() calls in App.jsx must not target backend protected endpoints
  const rawFetchLines = jsx
    .split('\n')
    .filter((ln) => /\bfetch\s*\(/.test(ln));
  for (const line of rawFetchLines) {
    assert.ok(!line.includes('/api/sessions') && !line.includes('/api/chat/stream') && !line.includes('/api/web/') && !line.includes('/api/document'), `Disallowed raw fetch: ${line}`);
  }

  // Sanitizer strips raw JWTs and database passwords
  const redacted = sanitizeAuthErrorText(
    'Error with Bearer eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1MSJ9.abc123xyz at postgresql://invalid_user:FakePass99!@db.example.invalid/testdb'
  );
  assert.ok(!redacted.includes('eyJhbGciOiJSUzI1NiJ9'));
  assert.ok(!redacted.includes('FakePass99!'));
  assert.ok(!redacted.includes('invalid_user'));
});
