/**
 * Moon AI Frontend — Shared Clerk-Authenticated API Client
 *
 * Security & Contract Guarantees:
 *   1. All protected `/api/*` requests acquire a fresh Clerk session JWT (`getToken`)
 *      and attach `Authorization: Bearer <token>`.
 *   2. Clerk publishable keys (`pk_*`) are strictly rejected if supplied as tokens.
 *   3. Session JWTs are never stored in `localStorage` or `sessionStorage`, and never logged.
 *   4. Missing or unavailable tokens fail closed on the client before issuing protected calls.
 *   5. Caller-spoofing `X-User-Id` headers are stripped; verified JWT `sub` is authoritative.
 *   6. Explicit development bypass only activates in local Vite `DEV` mode when opted in.
 *   7. Public read-only endpoints (`/api/health`, `/api/models`, `/api/model-info`,
 *      `/api/dataset/progress`, `/api/web/providers`) remain accessible without sign-in.
 */

export const PUBLIC_GET_ENDPOINTS = Object.freeze([
  '/api/health',
  '/api/model-info',
  '/api/models',
  '/api/dataset/progress',
  '/api/web/providers',
]);

export class AuthClientError extends Error {
  constructor(code, userMessage, statusCode = 401) {
    super(userMessage);
    this.name = 'AuthClientError';
    this.code = code;
    this.userMessage = userMessage;
    this.statusCode = statusCode;
    this.isAuthError = true;
  }
}

export function isPublishableClerkKey(value) {
  if (typeof value !== 'string') return false;
  return /^pk_(?:test|live)?_/i.test(value.trim());
}

export function normalizeApiPath(path) {
  const raw = String(path || '').trim();
  const noQuery = raw.split('?')[0].split('#')[0];
  if (noQuery.length > 1 && noQuery.endsWith('/')) {
    return noQuery.slice(0, -1);
  }
  return noQuery;
}

export function isPublicEndpoint(path, method = 'GET') {
  const normMethod = String(method || 'GET').toUpperCase();
  const normPath = normalizeApiPath(path);
  if (normMethod !== 'GET' && normMethod !== 'HEAD') {
    return false;
  }
  if (normPath === '/' || normPath.startsWith('/static/')) {
    return true;
  }
  return PUBLIC_GET_ENDPOINTS.includes(normPath);
}

export function isExplicitDevBypassEnabled(env = {}) {
  if (!env || env.DEV !== true || env.PROD === true) {
    return false;
  }
  if (String(env.SPACE_ID || '').trim() !== '') {
    return false;
  }
  const flag = String(env.VITE_DEV_AUTH_BYPASS || '').trim().toLowerCase();
  return flag === 'true' || flag === '1' || flag === 'yes';
}

export function sanitizeAuthErrorText(raw) {
  let msg = String(raw || '').trim();
  if (!msg) return '';
  // Redact JWTs (`header.payload.sig`)
  msg = msg.replace(/\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b/g, '[REDACTED_TOKEN]');
  // Redact Bearer values
  msg = msg.replace(/\bBearer\s+[A-Za-z0-9._-]+/gi, 'Bearer [REDACTED]');
  // Redact DB credentials
  msg = msg.replace(/([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)([^:\s/@]+):([^@\s/]+)@/g, '$1***:***@');
  if (msg.length > 260) {
    msg = `${msg.slice(0, 257)}...`;
  }
  return msg;
}

export function resolveApiTargetUrl(path, { apiBase = '', locationObj = null } = {}) {
  const cleanBase = String(apiBase || '').replace(/\/$/, '');
  const hostname = locationObj && typeof locationObj.hostname === 'string' ? locationObj.hostname : '';
  const isVercelOrLocal =
    hostname.includes('vercel.app') || hostname === 'localhost' || hostname === '127.0.0.1';
  if (String(path || '').startsWith('/api') && isVercelOrLocal) {
    return path;
  }
  if (String(path || '').startsWith('http://') || String(path || '').startsWith('https://')) {
    return path;
  }
  const normalizedPath = String(path || '').startsWith('/') ? path : `/${path || ''}`;
  return `${cleanBase}${normalizedPath}`;
}

async function acquireValidatedToken(getTokenFn, tokenOptions = undefined) {
  if (typeof getTokenFn !== 'function') {
    throw new AuthClientError(
      'TOKEN_UNAVAILABLE',
      'Authentication token provider is unavailable. Please sign in again.',
      401
    );
  }

  let rawToken;
  try {
    rawToken = tokenOptions ? await getTokenFn(tokenOptions) : await getTokenFn();
  } catch {
    throw new AuthClientError(
      'TOKEN_UNAVAILABLE',
      'Unable to retrieve an active session token. Please sign in again.',
      401
    );
  }

  const token = typeof rawToken === 'string' ? rawToken.trim() : '';
  if (!token || isPublishableClerkKey(token) || /\s/.test(token)) {
    throw new AuthClientError(
      'TOKEN_UNAVAILABLE',
      'Session authentication token is missing or invalid. Please sign in again.',
      401
    );
  }
  return token;
}

export async function buildHttpErrorFromResponse(res) {
  const status = res?.status || 500;
  let rawDetail = '';
  try {
    const ct = res.headers?.get?.('content-type') || '';
    if (ct.includes('application/json')) {
      const data = await res.json();
      if (data?.detail) {
        rawDetail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    }
  } catch {
    rawDetail = '';
  }
  const safeDetail = sanitizeAuthErrorText(rawDetail);

  if (status === 401) {
    return new AuthClientError(
      'SESSION_EXPIRED',
      'Your session has expired or is unauthorized (HTTP 401). Please sign in again.',
      401
    );
  }
  if (status === 403) {
    return new AuthClientError(
      'HTTP_403',
      safeDetail || 'Access forbidden (HTTP 403). You do not have permission for this resource.',
      403
    );
  }
  if (status === 502 || status === 503 || status === 504) {
    return new AuthClientError(
      'BACKEND_UNAVAILABLE',
      safeDetail || `Backend authentication or inference service is unavailable (HTTP ${status}).`,
      status
    );
  }
  return new AuthClientError(
    'HTTP_ERROR',
    safeDetail || `Request failed cleanly with status HTTP ${status}.`,
    status
  );
}

export function createMoonApiClient({
  fetchImpl = (...args) => fetch(...args),
  apiBase = '',
  getAuthState = () => ({ isLoaded: false, isSignedIn: false, getToken: null, devBypass: false }),
  getCustomGpuUrl = () => '',
  getLocation = () => (typeof window !== 'undefined' ? window.location : null),
  env = {},
} = {}) {
  const devBypassEnv = isExplicitDevBypassEnabled(env);

  const apiFetch = async (path, options = {}) => {
    const method = String(options.method || 'GET').toUpperCase();
    const requiresAuth = options.requiresAuth !== undefined
      ? Boolean(options.requiresAuth)
      : !isPublicEndpoint(path, method);

    const headers = { ...(options.headers || {}) };
    // Never forward caller-spoofing X-User-Id headers to the hardened backend
    delete headers['X-User-Id'];
    delete headers['x-user-id'];

    if (!headers['ngrok-skip-browser-warning']) {
      headers['ngrok-skip-browser-warning'] = 'true';
    }
    const customGpuUrl = String(getCustomGpuUrl?.() || '').trim();
    if (customGpuUrl && !headers['X-Custom-Gpu-Url']) {
      headers['X-Custom-Gpu-Url'] = customGpuUrl;
    }

    const authState = getAuthState?.() || {};
    const allowDevBypass = Boolean(authState.devBypass && isExplicitDevBypassEnabled({ ...env, VITE_DEV_AUTH_BYPASS: 'true' })) || devBypassEnv;
    let activeToken = null;

    if (requiresAuth) {
      // Never accept caller-injected publishable key as Bearer token
      const existingAuth = String(headers.Authorization || headers.authorization || '');
      if (existingAuth && isPublishableClerkKey(existingAuth.replace(/^Bearer\s+/i, ''))) {
        delete headers.Authorization;
        delete headers.authorization;
      }

      if (authState.isSignedIn) {
        activeToken = await acquireValidatedToken(authState.getToken);
        headers.Authorization = `Bearer ${activeToken}`;
      } else if (allowDevBypass) {
        delete headers.Authorization;
        delete headers.authorization;
      } else {
        throw new AuthClientError(
          'AUTH_REQUIRED',
          'Sign in with Clerk is required before using protected Moon AI features.',
          401
        );
      }
    }

    const targetUrl = resolveApiTargetUrl(path, {
      apiBase,
      locationObj: getLocation?.(),
    });

    const executeFetch = async (reqHeaders) => {
      const fetchOpts = {
        ...options,
        method,
        credentials: options.credentials || 'include',
        headers: reqHeaders,
      };
      delete fetchOpts.requiresAuth;

      try {
        return await fetchImpl(targetUrl, fetchOpts);
      } catch (err) {
        if (err && err.name === 'AbortError') {
          throw err;
        }
        throw new AuthClientError(
          'BACKEND_UNAVAILABLE',
          'Backend server is currently unreachable. Please check that the server is running and retry.',
          503
        );
      }
    };

    const firstRes = await executeFetch(headers);

    // On signed-in 401, attempt at most ONE forced Clerk token refresh (no infinite retries)
    if (requiresAuth && firstRes.status === 401 && authState.isSignedIn && typeof authState.getToken === 'function') {
      let refreshedToken = null;
      try {
        refreshedToken = await acquireValidatedToken(authState.getToken, { skipCache: true });
      } catch {
        refreshedToken = null;
      }
      if (refreshedToken && refreshedToken !== activeToken) {
        const retryHeaders = {
          ...headers,
          Authorization: `Bearer ${refreshedToken}`,
        };
        return await executeFetch(retryHeaders);
      }
    }

    return firstRes;
  };

  return {
    apiFetch,
    buildHttpErrorFromResponse,
    sanitizeAuthErrorText,
  };
}
