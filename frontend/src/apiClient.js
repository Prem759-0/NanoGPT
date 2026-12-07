/**
 * Moon AI Frontend — Shared Clerk-Authenticated API Client
 *
 * Security & Contract Guarantees:
 *   1. Relative `/api/*` routes resolve to the validated `VITE_API_URL` backend origin
 *      in production (including Vercel hosts) and use Vite's local `/api` proxy in
 *      local development when running on localhost / 127.0.0.1.
 *   2. Configured backend origins and absolute target URLs are validated against an
 *      explicit trusted-origin allowlist; malformed or insecure (`http://`)
 *      production backend URLs fail closed before calling `getToken()` or `fetch()`.
 *   3. All protected `/api/*` requests acquire a fresh Clerk session JWT (`getToken`)
 *      and attach `Authorization: Bearer <token>` ONLY to trusted backend origins.
 *   4. Clerk publishable keys (`pk_*`) are strictly rejected if supplied as tokens.
 *   5. Session JWTs are never stored in `localStorage` or `sessionStorage`, and never logged.
 *   6. Missing or unavailable tokens fail closed on the client before issuing protected calls.
 *   7. Caller-spoofing `X-User-Id` headers are stripped; verified JWT `sub` is authoritative.
 *   8. Public read-only endpoints (`/api/health`, `/api/models`, `/api/model-info`,
 *      `/api/dataset/progress`, `/api/web/providers`) remain accessible without sign-in.
 */

export const APPROVED_HF_BACKEND_ORIGIN = 'https://a7006418-moon-ai-backend.hf.space';

export const DEFAULT_TRUSTED_API_ORIGINS = Object.freeze([APPROVED_HF_BACKEND_ORIGIN]);

export const PUBLIC_GET_ENDPOINTS = Object.freeze([
  '/api/health',
  '/api/model-info',
  '/api/models',
  '/api/dataset/progress',
  '/api/web/providers',
]);

const _LOCAL_HOSTNAMES = new Set(['localhost', '127.0.0.1', '[::1]', '::1']);
const _PLACEHOLDER_MARKERS = ['your-', 'your_', '<', '>', 'placeholder', 'replace_me', 'changeme', 'xxxx'];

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

export function isLocalHostname(hostname) {
  const host = String(hostname || '').trim().toLowerCase();
  return _LOCAL_HOSTNAMES.has(host);
}

function isProductionContext(env = {}, locationObj = null) {
  if (env && env.PROD === true) {
    return true;
  }
  if (env && env.DEV === true && env.PROD !== true) {
    const locHost = String(locationObj?.hostname || '').trim().toLowerCase();
    return locHost !== '' && !isLocalHostname(locHost);
  }
  const locHost = String(locationObj?.hostname || '').trim().toLowerCase();
  if (locHost !== '') {
    return !isLocalHostname(locHost);
  }
  return Boolean(env && env.DEV === false);
}

function looksLikePlaceholderUrl(raw) {
  const low = String(raw || '').trim().toLowerCase();
  return _PLACEHOLDER_MARKERS.some((marker) => low.includes(marker));
}

function parseSingleOriginCandidate(rawOrigin, { requireHttps = false } = {}) {
  const raw = String(rawOrigin || '').trim();
  if (!raw || looksLikePlaceholderUrl(raw)) {
    throw new AuthClientError(
      'API_CONFIG_INVALID',
      'Configured backend API URL is empty or contains placeholder template text.',
      400
    );
  }

  let parsed;
  try {
    parsed = new URL(raw);
  } catch {
    throw new AuthClientError(
      'API_CONFIG_INVALID',
      `Malformed backend API URL '${sanitizeAuthErrorText(raw)}'.`,
      400
    );
  }

  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new AuthClientError(
      'API_CONFIG_INVALID',
      'Backend API URL must use HTTP or HTTPS protocol.',
      400
    );
  }
  if (parsed.username || parsed.password) {
    throw new AuthClientError(
      'API_CONFIG_INVALID',
      'Backend API URL must not embed credentials.',
      400
    );
  }
  if ((parsed.pathname && parsed.pathname !== '/') || parsed.search || parsed.hash) {
    throw new AuthClientError(
      'API_CONFIG_INVALID',
      'Backend API URL must be a bare origin without path, query, or hash.',
      400
    );
  }
  if (requireHttps && parsed.protocol !== 'https:') {
    throw new AuthClientError(
      'INSECURE_API_ORIGIN',
      'Production backend API URL must use HTTPS.',
      400
    );
  }
  if (requireHttps && isLocalHostname(parsed.hostname)) {
    throw new AuthClientError(
      'API_CONFIG_INVALID',
      'Production backend API URL cannot target localhost or loopback addresses.',
      400
    );
  }

  return parsed.origin.toLowerCase();
}

export function buildTrustedOriginSet(trustedOrigins = DEFAULT_TRUSTED_API_ORIGINS, env = {}, isProduction = true) {
  const rawList = [];
  if (Array.isArray(trustedOrigins)) {
    rawList.push(...trustedOrigins);
  }
  const extraRaw = String(env?.VITE_TRUSTED_API_ORIGINS || '').trim();
  if (extraRaw) {
    for (const part of extraRaw.split(',')) {
      if (part.trim()) rawList.push(part.trim());
    }
  }

  const allowed = new Set();
  for (const item of rawList) {
    try {
      const origin = parseSingleOriginCandidate(item, { requireHttps: isProduction });
      allowed.add(origin);
    } catch {
      // Skip malformed trusted origin entries safely (fail closed)
    }
  }

  if (!isProduction) {
    allowed.add('http://127.0.0.1:8000');
    allowed.add('http://localhost:8000');
    allowed.add('http://127.0.0.1:5173');
    allowed.add('http://localhost:5173');
  }
  return allowed;
}

export function validateApiOrigin(
  rawUrl,
  {
    isProduction = true,
    trustedOrigins = DEFAULT_TRUSTED_API_ORIGINS,
    env = {},
  } = {}
) {
  const normalizedOrigin = parseSingleOriginCandidate(rawUrl, { requireHttps: isProduction });
  const allowedSet = buildTrustedOriginSet(trustedOrigins, env, isProduction);
  if (!allowedSet.has(normalizedOrigin)) {
    throw new AuthClientError(
      'UNTRUSTED_API_ORIGIN',
      `Configured backend origin '${normalizedOrigin}' is not in the trusted Moon AI origin allowlist.`,
      400
    );
  }
  return normalizedOrigin;
}

export function resolveConfiguredApiBase(
  env = {},
  locationObj = null,
  { trustedOrigins = DEFAULT_TRUSTED_API_ORIGINS } = {}
) {
  const rawViteUrl = String(env?.VITE_API_URL || '').trim();
  const isLocalDev = Boolean(
    env &&
      env.DEV === true &&
      env.PROD !== true &&
      (!locationObj?.hostname || isLocalHostname(locationObj.hostname))
  );

  if (isLocalDev) {
    if (!rawViteUrl) {
      return { apiBase: '', useLocalProxy: true, configError: null };
    }
    try {
      const validated = validateApiOrigin(rawViteUrl, { isProduction: false, trustedOrigins, env });
      const parsed = new URL(validated);
      // In local Vite dev, route local loopback backend ports through Vite's /api & /static proxy
      if (isLocalHostname(parsed.hostname)) {
        return { apiBase: '', useLocalProxy: true, configError: null };
      }
      return { apiBase: validated, useLocalProxy: false, configError: null };
    } catch (err) {
      return {
        apiBase: '',
        useLocalProxy: false,
        configError:
          err instanceof AuthClientError
            ? err
            : new AuthClientError('API_CONFIG_INVALID', 'Invalid VITE_API_URL configuration.', 400),
      };
    }
  }

  const candidate = rawViteUrl || APPROVED_HF_BACKEND_ORIGIN;
  try {
    const validated = validateApiOrigin(candidate, { isProduction: true, trustedOrigins, env });
    return { apiBase: validated, useLocalProxy: false, configError: null };
  } catch (err) {
    return {
      apiBase: '',
      useLocalProxy: false,
      configError:
        err instanceof AuthClientError
          ? err
          : new AuthClientError('API_CONFIG_INVALID', 'Invalid VITE_API_URL configuration.', 400),
    };
  }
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
  let checkPath = String(path || '').trim();
  if (/^https?:\/\//i.test(checkPath)) {
    try {
      checkPath = new URL(checkPath).pathname;
    } catch {
      return false;
    }
  }
  const normPath = normalizeApiPath(checkPath);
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

export function resolveApiTargetUrl(
  path,
  {
    apiBase = '',
    locationObj = null,
    env = {},
    trustedOrigins = DEFAULT_TRUSTED_API_ORIGINS,
  } = {}
) {
  const rawPath = String(path || '').trim();
  if (!rawPath || rawPath.startsWith('//')) {
    throw new AuthClientError('API_CONFIG_INVALID', 'Malformed or protocol-relative API request path.', 400);
  }

  const isProd = isProductionContext(env, locationObj);
  const locHost = String(locationObj?.hostname || '').trim().toLowerCase();
  const isLocalViteDev = Boolean(
    env &&
      env.DEV === true &&
      env.PROD !== true &&
      (!locHost || isLocalHostname(locHost))
  );

  const effectiveTrusted = buildTrustedOriginSet(trustedOrigins, env, isProd);
  const cleanBaseRaw = String(apiBase || '').trim();
  let validatedBase = '';
  if (cleanBaseRaw) {
    validatedBase = validateApiOrigin(cleanBaseRaw, {
      isProduction: isProd,
      trustedOrigins,
      env,
    });
  }

  // Absolute URL target: validate strictly against trusted origin allowlist before allowing tokens
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(rawPath)) {
    let parsedTarget;
    try {
      parsedTarget = new URL(rawPath);
    } catch {
      throw new AuthClientError('API_CONFIG_INVALID', 'Malformed absolute API URL.', 400);
    }
    if (parsedTarget.protocol !== 'https:' && parsedTarget.protocol !== 'http:') {
      throw new AuthClientError('API_CONFIG_INVALID', 'Unsupported API URL protocol.', 400);
    }
    if (isProd && parsedTarget.protocol !== 'https:') {
      throw new AuthClientError('INSECURE_API_ORIGIN', 'Insecure HTTP target is prohibited in production.', 400);
    }
    if (parsedTarget.username || parsedTarget.password) {
      throw new AuthClientError('API_CONFIG_INVALID', 'API URL must not contain embedded credentials.', 400);
    }
    const targetOrigin = parsedTarget.origin.toLowerCase();
    const isAllowedTarget =
      (validatedBase && targetOrigin === validatedBase) || effectiveTrusted.has(targetOrigin);
    if (!isAllowedTarget) {
      throw new AuthClientError(
        'UNTRUSTED_API_ORIGIN',
        `Refusing to send Moon AI requests or tokens to untrusted origin '${targetOrigin}'.`,
        400
      );
    }
    return parsedTarget.toString();
  }

  const normalizedPath = rawPath.startsWith('/') ? rawPath : `/${rawPath}`;

  if (isLocalViteDev) {
    if (!validatedBase || isLocalHostname(new URL(validatedBase).hostname)) {
      return normalizedPath;
    }
    return `${validatedBase}${normalizedPath}`;
  }

  if (!validatedBase) {
    if (isProd) {
      throw new AuthClientError(
        'API_CONFIG_INVALID',
        'Production backend URL (VITE_API_URL) is missing or invalid.',
        400
      );
    }
    return normalizedPath;
  }

  return `${validatedBase}${normalizedPath}`;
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
  apiBase = undefined,
  trustedOrigins = DEFAULT_TRUSTED_API_ORIGINS,
  getAuthState = () => ({ isLoaded: false, isSignedIn: false, getToken: null, devBypass: false }),
  getCustomGpuUrl = () => '',
  getLocation = () => (typeof window !== 'undefined' ? window.location : null),
  env = {},
  initialConfigError = null,
} = {}) {
  const devBypassEnv = isExplicitDevBypassEnabled(env);

  const apiFetch = async (path, options = {}) => {
    if (initialConfigError) {
      throw initialConfigError;
    }

    const locationObj = getLocation?.();
    const resolvedBase =
      apiBase !== undefined
        ? apiBase
        : (() => {
            const cfg = resolveConfiguredApiBase(env, locationObj, { trustedOrigins });
            if (cfg.configError) {
              throw cfg.configError;
            }
            return cfg.apiBase;
          })();

    // Validate and resolve URL BEFORE minting any Clerk JWT
    const targetUrl = resolveApiTargetUrl(path, {
      apiBase: resolvedBase,
      locationObj,
      env,
      trustedOrigins,
    });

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
    const allowDevBypass =
      Boolean(authState.devBypass && isExplicitDevBypassEnabled({ ...env, VITE_DEV_AUTH_BYPASS: 'true' })) ||
      devBypassEnv;
    let activeToken = null;

    if (requiresAuth) {
      // Double-check target origin trust if targetUrl is absolute before attaching JWT
      if (/^https?:\/\//i.test(targetUrl)) {
        const isProd = isProductionContext(env, locationObj);
        validateApiOrigin(new URL(targetUrl).origin, {
          isProduction: isProd,
          trustedOrigins,
          env,
        });
      }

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
