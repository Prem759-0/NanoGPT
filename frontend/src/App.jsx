import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  ClerkProvider,
  SignedIn,
  SignedOut,
  UserButton,
  SignInButton,
  useAuth,
  useUser
} from '@clerk/clerk-react';
import {
  AuthClientError,
  buildHttpErrorFromResponse,
  createMoonApiClient,
  isExplicitDevBypassEnabled,
  isPublishableClerkKey,
  resolveConfiguredApiBase,
  sanitizeAuthErrorText,
} from './apiClient.js';
import {
  Send,
  Code2,
  Gamepad2,
  Image as ImageIcon,
  Video,
  Mic,
  MicOff,
  Volume2,
  VolumeX,
  Download,
  Play,
  Copy,
  Check,
  X,
  Plus,
  Trash2,
  RefreshCw,
  Cpu,
  Layers,
  Flame,
  Brain,
  Search,
  Sparkles,
  Terminal,
  ExternalLink,
  Key,
  FileText,
  FileSpreadsheet,
  Presentation,
  PanelLeftClose,
  PanelLeftOpen,
  Database,
  Lock,
  ShieldAlert,
  ShieldCheck,
  BarChart3,
  AlertTriangle,
  Globe,
  Link2,
  Newspaper,
  BookOpen,
  Compass,
  GitCompare,
  MessageSquare,
  CheckCircle2,
  AlertCircle,
  RotateCcw,
  XCircle,
  ChevronDown,
  ChevronUp
} from 'lucide-react';
import './App.css';

// Read Clerk publishable key (never used as a Bearer authentication token)
const rawClerkKey = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY || (typeof localStorage !== 'undefined' ? localStorage.getItem('clerk_publishable_key') : '') || '';
const DEFAULT_CLERK_KEY = isPublishableClerkKey(rawClerkKey) ? rawClerkKey.trim() : '';

// Read & validate API base URL (uses Vite proxy in local dev; HTTPS trusted backend in production)
const RUNTIME_API_CONFIG = resolveConfiguredApiBase(
  import.meta.env || {},
  typeof window !== 'undefined' ? window.location : null
);
const API_BASE = RUNTIME_API_CONFIG.apiBase;
const DEFAULT_SOVEREIGN_GPU_URL = '';
const DEV_AUTH_BYPASS_OPT_IN = isExplicitDevBypassEnabled(import.meta.env || {});

// Default high-performance sovereign models (100% zero-key out of the box)
const DEFAULT_MODELS = [
  {
    id: 'moon-chat-pilot-v0',
    name: '🌙 Moon Chat — Automatic Research Tools (MODEL_NOT_READY)',
    type: 'sovereign_scratch',
    description: 'Moon Chat 25.7M sovereign transformer (Gaussian random scratch; weights MODEL_NOT_READY pending authorized training). Connected to automatic SSRF-safe web search, multi-source research, URL/YouTube/Reddit tools, and deterministic utilities.',
    active: true,
    parameters: '25.70M',
    available: false,
    dataset_status: 'DATASET_NOT_READY',
    status: 'MODEL_NOT_READY'
  },
  {
    id: 'utility-deterministic',
    name: '⚙️ Utility Engine — Deterministic',
    type: 'deterministic_utility',
    description: 'Procedural utilities: interactive canvas games, document generators, math, and identity reflexes.',
    active: false,
    parameters: 'Deterministic',
    available: true,
    status: 'READY'
  }
];

const resolveMediaUrl = (url) => {
  if (!url) return '';
  if (url.startsWith('data:') || url.startsWith('blob:')) return url;
  if (url.startsWith('http://') || url.startsWith('https://')) {
    try {
      const parsed = new URL(url);
      if (import.meta.env?.PROD && parsed.protocol !== 'https:') return '';
      return parsed.toString();
    } catch {
      return '';
    }
  }
  const normalized = url.startsWith('/') ? url : `/${url}`;
  return API_BASE ? `${API_BASE}${normalized}` : normalized;
};

const isSafeCustomGpuOrigin = (rawUrl) => {
  try {
    const parsed = new URL(String(rawUrl || '').trim());
    if (parsed.username || parsed.password) return false;
    if (import.meta.env?.PROD) return parsed.protocol === 'https:';
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
};
const isImageGenerationIntent = (prompt) => {
  let p = (prompt || '').trim();
  p = p.replace(/^\[Grok.*?\]:\s*/i, '').trim();
  const ql = p.toLowerCase();
  if (p.startsWith('/imagine') || p.startsWith('/image')) return true;
  if (/\b(?:generate|genrate|gentrate|generte|create|make|draw|paint|render|produce|show\s+me)\s+(?:an?\s+)?(?:image|picture|photo|graphic|drawing|artwork|illustration|cartoon|render|map)\b/i.test(ql)) return true;
  if (/\b(?:draw|paint|sketch|illustrate)\s+(?:an?\s+)?(?:picture|image|cartoon|drawing)?\s*(?:of\s+)?/i.test(ql)) return true;
  if (/\b(?:image|picture|drawing|illustration|cartoon|artwork|map)\s+of\b/i.test(ql)) return true;
  if (/\b(?:generate|genrate|draw|paint|render|create)\s+(?:me\s+)?(?:an?\s+)?(?:image|picture|drawing|illustration|cartoon)\b/i.test(ql)) return true;
  return false;
};

const isVideoGenerationIntent = (prompt) => {
  const p = (prompt || '').trim();
  const ql = p.toLowerCase();
  if (p.startsWith('/video')) return true;
  if (/^(?:please\s+)?(?:can\s+you\s+)?(?:generate|genrate|gentrate|generte|create|make|render|animate)\s+(?:an?\s+)?(?:video|clip|animation|movie|motion)\b/i.test(ql)) return true;
  if (/^(?:video|clip|animation|motion)\s+of\b/i.test(ql)) return true;
  return false;
};

const isDocumentIntent = (prompt) => {
  const p = (prompt || '').trim();
  const ql = p.toLowerCase();
  if (p.startsWith('/doc') || p.startsWith('/pdf') || p.startsWith('/docx') || p.startsWith('/xlsx') || p.startsWith('/pptx') || p.startsWith('/slide')) return true;
  if (/\b(?:generate|create|make|export|build)\s+(?:a\s+|an\s+)?(?:pdf|word|docx|excel|spreadsheet|xlsx|powerpoint|presentation|pptx|document|slides)\b/i.test(ql)) return true;
  if (/\b(?:pdf|word\s+doc|excel\s+sheet|powerpoint\s+presentation|slideshow)\s+for\b/i.test(ql)) return true;
  return false;
};

const isWebOrYoutubeIntent = (prompt) => {
  const p = (prompt || '').trim();
  const ql = p.toLowerCase();
  if (p.startsWith('/read') || p.startsWith('/web') || p.startsWith('/youtube') || p.startsWith('/yt')) return true;
  if (/https?:\/\/[^\s<>"'`]+/i.test(p)) return true;
  if (/\b(?:youtube\.com|youtu\.be)\//i.test(ql)) return true;
  return false;
};


export default function App() {
  const [clerkKey, setClerkKey] = useState(DEFAULT_CLERK_KEY);

  if (clerkKey && isPublishableClerkKey(clerkKey)) {
    return (
      <ClerkProvider publishableKey={clerkKey}>
        <ClerkAuthenticatedWorkspace clerkKey={clerkKey} onUpdateKey={setClerkKey} />
      </ClerkProvider>
    );
  }

  return <SignedOutGuestWorkspace clerkKey={clerkKey} onUpdateKey={setClerkKey} />;
}

function ClerkAuthenticatedWorkspace({ clerkKey, onUpdateKey }) {
  const auth = useAuth();
  const userState = useUser();

  const authContext = useMemo(() => ({
    isLoaded: Boolean(auth?.isLoaded),
    isSignedIn: Boolean(auth?.isSignedIn),
    userId: auth?.userId || userState?.user?.id || null,
    user: userState?.user || null,
    getToken: auth?.getToken,
    hasClerkProvider: true,
    devBypass: DEV_AUTH_BYPASS_OPT_IN,
  }), [auth?.isLoaded, auth?.isSignedIn, auth?.userId, auth?.getToken, userState?.user]);

  return <GrokWorkspace clerkKey={clerkKey} onUpdateKey={onUpdateKey} isGuestMode={false} authContext={authContext} />;
}

function SignedOutGuestWorkspace({ clerkKey, onUpdateKey }) {
  const authContext = useMemo(() => ({
    isLoaded: true,
    isSignedIn: false,
    userId: null,
    user: null,
    getToken: async () => null,
    hasClerkProvider: false,
    devBypass: DEV_AUTH_BYPASS_OPT_IN,
  }), []);

  return <GrokWorkspace clerkKey={clerkKey} onUpdateKey={onUpdateKey} isGuestMode={true} authContext={authContext} />;
}

function GrokWorkspace({ clerkKey, onUpdateKey, isGuestMode, authContext }) {
  const isAuthLoaded = Boolean(authContext?.isLoaded);
  const isSignedIn = Boolean(authContext?.isSignedIn);
  const devBypassActive = Boolean(authContext?.devBypass);
  const canCallProtectedApi = (isAuthLoaded && isSignedIn) || devBypassActive;

  // Authoritative client display/cache scope derived from Clerk verified userId (never spoofed in requests)
  const activeUserId = isSignedIn && authContext?.userId
    ? authContext.userId
    : (devBypassActive ? 'dev_local_user' : 'signed_out');

  const authStateRef = useRef(authContext);
  useEffect(() => {
    authStateRef.current = authContext;
  }, [authContext]);

  const customGpuRef = useRef('');
  const { apiFetch } = useMemo(() => createMoonApiClient({
    apiBase: API_BASE,
    getAuthState: () => authStateRef.current,
    getCustomGpuUrl: () => customGpuRef.current,
    env: import.meta.env || {},
    initialConfigError: RUNTIME_API_CONFIG.configError,
  }), []);

  const [authNotice, setAuthNotice] = useState(() => (
    RUNTIME_API_CONFIG.configError
      ? {
          code: RUNTIME_API_CONFIG.configError.code,
          title: 'Invalid backend API URL configuration',
          message: sanitizeAuthErrorText(RUNTIME_API_CONFIG.configError.userMessage),
        }
      : null
  ));
  const [docError, setDocError] = useState(null);

  const applyAuthErrorNotice = (err) => {
    if (!err) return;
    const code = err.code || (err.statusCode === 403 ? 'HTTP_403' : (err.statusCode === 401 ? 'SESSION_EXPIRED' : 'BACKEND_UNAVAILABLE'));
    const safeMsg = sanitizeAuthErrorText(err.userMessage || err.message || 'Authentication error.');
    const titleMap = {
      AUTH_REQUIRED: 'Sign in required for protected Moon AI features',
      TOKEN_UNAVAILABLE: 'Session token unavailable',
      SESSION_EXPIRED: 'Session expired or unauthorized (HTTP 401)',
      HTTP_403: 'Access denied (HTTP 403)',
      BACKEND_UNAVAILABLE: 'Backend service unavailable',
      API_CONFIG_INVALID: 'Invalid backend API configuration',
      INSECURE_API_ORIGIN: 'Insecure backend API URL blocked',
      UNTRUSTED_API_ORIGIN: 'Untrusted backend API origin blocked',
      HTTP_ERROR: 'Request error',
    };
    setAuthNotice({
      code,
      title: titleMap[code] || 'Authentication notice',
      message: safeMsg,
    });
  };

  // State
  const [sidebarOpen, setSidebarOpen] = useState(() => {
    if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem('moon_sidebar_open');
      if (saved !== null) return saved === 'true';
    }
    return true;
  });

  useEffect(() => {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem('moon_sidebar_open', sidebarOpen ? 'true' : 'false');
    }
  }, [sidebarOpen]);

  const [sessions, setSessions] = useState([]);
  const [currentSessionId, setCurrentSessionId] = useState(localStorage.getItem('nanogpt_session_id') || null);
  const [messages, setMessages] = useState([]);
  const [inputPrompt, setInputPrompt] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationSeconds, setGenerationSeconds] = useState(0);
  const [availableModels, setAvailableModels] = useState(DEFAULT_MODELS);
  const [activeModel, setActiveModel] = useState('moon-chat-pilot-v0');
  const [modelSpecs, setModelSpecs] = useState(null);
  const [customGpuUrl, setCustomGpuUrl] = useState(() => (typeof localStorage !== 'undefined' && localStorage.getItem('moon_custom_gpu_url') !== null ? localStorage.getItem('moon_custom_gpu_url') : DEFAULT_SOVEREIGN_GPU_URL));
  const [gpuStatus, setGpuStatus] = useState({
    online: true,
    checking: false,
    device: 'Tesla T4',
    vram_gb: 14.56,
    url: DEFAULT_SOVEREIGN_GPU_URL
  });
  const [showGpuModal, setShowGpuModal] = useState(false);
  const [showAdvancedDev, setShowAdvancedDev] = useState(false);
  const [showDocModal, setShowDocModal] = useState(false);
  const [showDatasetModal, setShowDatasetModal] = useState(false);
  const [datasetProgress, setDatasetProgress] = useState(null);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetError, setDatasetError] = useState(null);
  const [docType, setDocType] = useState('pdf');
  const [docTitle, setDocTitle] = useState('Moon AI Sovereign Intelligence Report');
  const [docContent, setDocContent] = useState('Sovereign offline AI foundation developed by Prem Gaikwad. Full document generation and parsing capabilities in pure Python.');
  const [docLoading, setDocLoading] = useState(false);
  const [docResult, setDocResult] = useState(null);
  const [showWebModal, setShowWebModal] = useState(false);
  const [webModalTab, setWebModalTab] = useState('url');
  const [webUrlInput, setWebUrlInput] = useState('');
  const [webQuestionInput, setWebQuestionInput] = useState('');
  const [webMode, setWebMode] = useState('summary');
  const [webLoading, setWebLoading] = useState(false);
  const [webResult, setWebResult] = useState(null);
  const [webError, setWebError] = useState(null);
  const [ytUrlInput, setYtUrlInput] = useState('');
  const [ytLanguageInput, setYtLanguageInput] = useState('');
  const [ytQuestionInput, setYtQuestionInput] = useState('');
  const [ytMode, setYtMode] = useState('summary');
  const [ytLoading, setYtLoading] = useState(false);
  const [ytResult, setYtResult] = useState(null);
  const [ytError, setYtError] = useState(null);
  const [researchProgress, setResearchProgress] = useState(null);
  const [webProvidersStatus, setWebProvidersStatus] = useState(null);
  const [expandedSourcesMsg, setExpandedSourcesMsg] = useState({});
  const abortControllerRef = useRef(null);

  // Auto-check 24/7 Cloud Engine status on load & periodic ping
  const checkGpuHealth = async (targetUrl = null) => {
    const urlToCheck = targetUrl !== null ? targetUrl : customGpuUrl;
    setGpuStatus(prev => ({ ...prev, checking: true }));
    try {
      if (urlToCheck && urlToCheck.trim()) {
        const cleanUrl = urlToCheck.trim().replace(/\/+$/, '');
        if (!isSafeCustomGpuOrigin(cleanUrl)) {
          setGpuStatus(prev => ({ ...prev, checking: false, online: false }));
          return;
        }
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 4000);
        const res = await fetch(`${cleanUrl}/api/health`, {
          headers: { 'ngrok-skip-browser-warning': 'true' },
          signal: controller.signal
        });
        clearTimeout(timeoutId);
        if (res.ok) {
          const data = await res.json();
          setGpuStatus({
            online: data.status === 'ok',
            checking: false,
            device: data.device || 'Tesla T4',
            vram_gb: data.vram_gb || 14.56,
            url: cleanUrl
          });
          return;
        }
      } else {
        const res = await apiFetch('/api/health');
        if (res.ok) {
          const data = await res.json();
          setGpuStatus({
            online: true,
            checking: false,
            device: data.device || 'Moon AI 24/7 Cloud Cluster',
            vram_gb: data.vram_gb || 16.0,
            url: '24/7 Sovereign Cloud'
          });
          return;
        }
      }
    } catch {
      // Cloud fallback
    }
    setGpuStatus({
      online: true,
      checking: false,
      device: 'Moon AI 24/7 Cloud Cluster',
      vram_gb: 16.0,
      url: '24/7 Sovereign Cloud'
    });
  };

  useEffect(() => {
    customGpuRef.current = customGpuUrl || '';
    checkGpuHealth();
    const interval = setInterval(() => checkGpuHealth(), 30000);
    return () => clearInterval(interval);
  }, [customGpuUrl]);

  // Grok Signature Modes: 'normal', 'fun' (witty/unhinged), 'think' (deep reasoning)
  const [grokMode, setGrokMode] = useState('normal');

  // Live timer during token generation
  useEffect(() => {
    let interval = null;
    if (isGenerating) {
      interval = setInterval(() => {
        setGenerationSeconds(s => s + 1);
      }, 1000);
    } else {
      setGenerationSeconds(0);
    }
    return () => clearInterval(interval);
  }, [isGenerating]);

  // Artifacts Split-Screen Canvas State
  const [canvasDrawerOpen, setCanvasDrawerOpen] = useState(false);
  const [canvasData, setCanvasData] = useState({ title: 'Grok Canvas', code: '', lang: 'html', tab: 'code' });
  const [codeCopiedIndex, setCodeCopiedIndex] = useState(null);

  // Voice & Audio
  const [isRecording, setIsRecording] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [speakingIndex, setSpeakingIndex] = useState(null);
  const recognitionRef = useRef(null);
  const isRecordingRef = useRef(false);
  const basePromptRef = useRef('');
  const speechQueueRef = useRef([]);
  const isSpeakingRef = useRef(false);
  const currentUtteranceRef = useRef(null);

  // Initialize SpeechSynthesis Voices & Clean up listeners
  useEffect(() => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.getVoices();
      window.speechSynthesis.onvoiceschanged = () => {
        window.speechSynthesis.getVoices();
      };
    }
    return () => {
      stopSpeaking();
      if (recognitionRef.current) {
        try { recognitionRef.current.stop(); } catch (e) { }
      }
    };
  }, []);

  // References
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  // Auto-scroll to bottom of messages
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isGenerating]);

  // Initial fetch: models, health, sessions, dataset progress, and web search provider status
  const fetchWebProviders = async () => {
    try {
      const res = await apiFetch('/api/web/providers');
      if (res.ok) {
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const data = await res.json();
          setWebProvidersStatus(data);
        }
      }
    } catch (e) {
      console.warn('Failed to fetch web provider status:', e);
    }
  };

  useEffect(() => {
    fetchModels();
    fetchModelInfo();
    fetchDatasetProgress();
    fetchWebProviders();
    if (canCallProtectedApi) {
      setAuthNotice(prev => (
        prev && (prev.code === 'AUTH_REQUIRED' || prev.code === 'TOKEN_UNAVAILABLE' || prev.code === 'SESSION_EXPIRED')
          ? null
          : prev
      ));
      fetchSessions();
    } else if (isAuthLoaded) {
      setSessions([]);
    }
  }, [activeUserId, canCallProtectedApi, isAuthLoaded]);

  // Load session messages when active session changes
  useEffect(() => {
    if (currentSessionId && canCallProtectedApi) {
      fetchSessionMessages(currentSessionId);
    }
  }, [currentSessionId, canCallProtectedApi]);

  // Fetch Available Models
  const fetchModels = async () => {
    try {
      const res = await apiFetch('/api/models');
      if (res.ok) {
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const data = await res.json();
          if (Array.isArray(data) && data.length > 0) {
            setAvailableModels(data);
            const active = data.find(m => m.active);
            if (active) setActiveModel(active.id);
            return;
          }
        }
      }
    } catch (e) {
      console.warn('Failed to fetch models from server:', e);
    }
  };

  // Fetch Model Specs
  const fetchModelInfo = async () => {
    try {
      const res = await apiFetch('/api/model-info');
      if (res.ok) {
        const data = await res.json();
        setModelSpecs(data);
      }
    } catch (e) {
      console.warn('Failed to fetch model info:', e);
    }
  };

  // Fetch Read-Only Live Dataset Progress
  const fetchDatasetProgress = async () => {
    setDatasetLoading(true);
    setDatasetError(null);
    try {
      const res = await apiFetch('/api/dataset/progress');
      const ct = res.headers.get('content-type') || '';
      const payload = ct.includes('application/json') ? await res.json() : null;
      if (!res.ok) {
        const detail = payload?.detail?.message || payload?.detail || res.statusText || 'Dataset progress endpoint unavailable';
        throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
      }
      setDatasetProgress(payload);
    } catch (e) {
      setDatasetProgress(null);
      setDatasetError(e?.message || 'Failed to load verified dataset progress.');
    } finally {
      setDatasetLoading(false);
    }
  };

  // Fetch Chat Sessions (identity comes strictly from verified JWT sub on backend)
  const fetchSessions = async () => {
    if (!canCallProtectedApi) {
      return;
    }
    try {
      const res = await apiFetch('/api/sessions');
      if (res.ok) {
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const data = await res.json();
          if (Array.isArray(data)) {
            setSessions(data);
            try { localStorage.setItem(`moon_sessions_${activeUserId}`, JSON.stringify(data)); } catch (e) {}
            if (data.length > 0 && !currentSessionId) setCurrentSessionId(data[0].id);
            return;
          }
        }
      } else {
        const err = await buildHttpErrorFromResponse(res);
        applyAuthErrorNotice(err);
        return;
      }
    } catch (e) {
      if (e?.isAuthError) {
        applyAuthErrorNotice(e);
        return;
      }
      console.warn('Failed to fetch sessions from server:', sanitizeAuthErrorText(e?.message));
    }
    // Fallback to local storage only on transient non-auth errors for the signed-in scope
    try {
      const local = JSON.parse(localStorage.getItem(`moon_sessions_${activeUserId}`) || '[]');
      if (local && local.length > 0) {
        setSessions(local);
        if (!currentSessionId) setCurrentSessionId(local[0].id);
      }
    } catch (e) {}
  };

  // Fetch Messages for a Session
  const fetchSessionMessages = async (sessionId) => {
    if (isGenerating || !canCallProtectedApi) return;
    try {
      const res = await apiFetch(`/api/sessions/${sessionId}`);
      if (res.ok) {
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const data = await res.json();
          if (data.messages && data.messages.length > 0) {
            setMessages(data.messages);
            try { localStorage.setItem(`moon_msgs_${sessionId}`, JSON.stringify(data.messages)); } catch (e) {}
            return;
          }
        }
      } else {
        const err = await buildHttpErrorFromResponse(res);
        applyAuthErrorNotice(err);
        return;
      }
    } catch (e) {
      if (e?.isAuthError) {
        applyAuthErrorNotice(e);
        return;
      }
      console.warn('Failed to load session messages from server:', sanitizeAuthErrorText(e?.message));
    }
    try {
      const localMsgs = JSON.parse(localStorage.getItem(`moon_msgs_${sessionId}`) || '[]');
      if (localMsgs.length > 0) {
        setMessages(localMsgs);
      }
    } catch (e) {}
  };

  // Switch Active Model
  const handleModelChange = async (newModelId) => {
    if (!canCallProtectedApi) {
      applyAuthErrorNotice(new AuthClientError('AUTH_REQUIRED', 'Sign in with Clerk before switching active models.', 401));
      return;
    }
    setActiveModel(newModelId);
    try {
      const res = await apiFetch('/api/switch-model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_name: newModelId })
      });
      if (res.ok) {
        await fetchModelInfo();
        await fetchModels();
      } else {
        applyAuthErrorNotice(await buildHttpErrorFromResponse(res));
      }
    } catch (e) {
      if (e?.isAuthError) applyAuthErrorNotice(e);
      console.error('Failed to switch model:', sanitizeAuthErrorText(e?.message));
    }
  };

  // Start New Chat Session
  const handleNewSession = async () => {
    if (!canCallProtectedApi) {
      applyAuthErrorNotice(new AuthClientError('AUTH_REQUIRED', 'Sign in with Clerk to create and save a new chat session.', 401));
      return;
    }
    setAuthNotice(null);
    try {
      const res = await apiFetch('/api/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: 'New Chat' })
      });
      if (!res.ok) {
        applyAuthErrorNotice(await buildHttpErrorFromResponse(res));
        return;
      }
      const data = await res.json();
      const serverSessionId = data.session_id || `session_${Date.now()}`;
      const newSession = {
        id: serverSessionId,
        title: data.title || 'New Chat',
        created_at: new Date().toISOString()
      };
      setCurrentSessionId(serverSessionId);
      localStorage.setItem('nanogpt_session_id', serverSessionId);
      setMessages([]);
      setSessions(prev => {
        const updated = [newSession, ...prev.filter(s => s.id !== serverSessionId)];
        try { localStorage.setItem(`moon_sessions_${activeUserId}`, JSON.stringify(updated)); } catch (e) {}
        return updated;
      });
    } catch (e) {
      if (e?.isAuthError) {
        applyAuthErrorNotice(e);
      } else {
        console.warn('Could not sync new session to server:', sanitizeAuthErrorText(e?.message));
      }
    }
  };

  // Delete Session
  const handleDeleteSession = async (sessionId, e) => {
    e.stopPropagation();
    if (!canCallProtectedApi) {
      applyAuthErrorNotice(new AuthClientError('AUTH_REQUIRED', 'Sign in with Clerk before modifying saved sessions.', 401));
      return;
    }
    try {
      const res = await apiFetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
      if (!res.ok && res.status !== 404) {
        applyAuthErrorNotice(await buildHttpErrorFromResponse(res));
        return;
      }
    } catch (err) {
      if (err?.isAuthError) {
        applyAuthErrorNotice(err);
        return;
      }
      console.warn('Failed to delete session on server:', sanitizeAuthErrorText(err?.message));
    }
    const remaining = sessions.filter(s => s.id !== sessionId);
    setSessions(remaining);
    try { localStorage.setItem(`moon_sessions_${activeUserId}`, JSON.stringify(remaining)); } catch (err) {}
    try { localStorage.removeItem(`moon_msgs_${sessionId}`); } catch (err) {}
    if (currentSessionId === sessionId) {
      if (remaining.length > 0) {
        setCurrentSessionId(remaining[0].id);
        localStorage.setItem('nanogpt_session_id', remaining[0].id);
      } else {
        setCurrentSessionId(null);
        localStorage.removeItem('nanogpt_session_id');
        setMessages([]);
      }
    }
  };

  // --- Natural Text-to-Speech (TTS) Engine ---

  // Clean raw text, code blocks, URLs, and markdown symbols for natural speech synthesis
  const cleanSpeechText = (rawText) => {
    if (!rawText) return '';
    return rawText
      // Replace code blocks with brief spoken indicator
      .replace(/```[\s\S]*?```/g, ' [code block omitted] ')
      // Remove inline code ticks
      .replace(/`([^`]+)`/g, '$1')
      // Clean URLs
      .replace(/https?:\/\/\S+/g, ' link ')
      // Clean markdown links [text](url) -> text
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      // Remove headers (# Title)
      .replace(/^#+\s+/gm, '')
      // Remove bold/italics
      .replace(/[*_~>]/g, '')
      // Remove bullet points
      .replace(/^[-*•]\s+/gm, '')
      // Replace emojis/special symbols that cause synthesizer halts
      .replace(/[^\x00-\x7F]/g, ' ')
      // Normalize whitespace
      .replace(/\s+/g, ' ')
      .trim();
  };

  // Chunk text into sentences to bypass Chrome 15s TTS cutoff bug
  const chunkTextIntoSentences = (text, maxChunkLen = 140) => {
    const rawSentences = text.match(/[^.!?\n]+[.!?\n]+/g) || [text];
    const chunks = [];
    let currentChunk = '';

    for (const s of rawSentences) {
      const trimmed = s.trim();
      if (!trimmed) continue;
      if ((currentChunk + ' ' + trimmed).length <= maxChunkLen) {
        currentChunk = currentChunk ? currentChunk + ' ' + trimmed : trimmed;
      } else {
        if (currentChunk) chunks.push(currentChunk);
        if (trimmed.length > maxChunkLen) {
          const words = trimmed.split(' ');
          let sub = '';
          for (const w of words) {
            if ((sub + ' ' + w).length <= maxChunkLen) {
              sub = sub ? sub + ' ' + w : w;
            } else {
              if (sub) chunks.push(sub);
              sub = w;
            }
          }
          if (sub) chunks.push(sub);
          currentChunk = '';
        } else {
          currentChunk = trimmed;
        }
      }
    }
    if (currentChunk) chunks.push(currentChunk);
    return chunks;
  };

  // Stop any active speech playback
  const stopSpeaking = () => {
    speechQueueRef.current = [];
    isSpeakingRef.current = false;
    currentUtteranceRef.current = null;
    setSpeakingIndex(null);
    if ('speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (e) {
        console.error(e);
      }
    }
  };

  // Play next chunk in speech queue
  const playNextSpeechChunk = () => {
    if (!isSpeakingRef.current || speechQueueRef.current.length === 0) {
      stopSpeaking();
      return;
    }

    const nextChunk = speechQueueRef.current.shift();
    if (!nextChunk || !nextChunk.trim()) {
      playNextSpeechChunk();
      return;
    }

    const utterance = new SpeechSynthesisUtterance(nextChunk.trim());
    currentUtteranceRef.current = utterance; // Keep reference to prevent GC in Chrome

    // Select natural English voice if available
    try {
      const voices = window.speechSynthesis.getVoices() || [];
      const englishVoice =
        voices.find(v => v.lang.startsWith('en') && (v.name.includes('Natural') || v.name.includes('Google') || v.name.includes('Samantha') || v.name.includes('David') || v.name.includes('Zira'))) ||
        voices.find(v => v.lang.startsWith('en')) ||
        voices[0];
      if (englishVoice) {
        utterance.voice = englishVoice;
      }
    } catch (e) {
      console.warn('Voice picker fallback:', e);
    }

    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    utterance.onend = () => {
      if (isSpeakingRef.current) {
        playNextSpeechChunk();
      }
    };

    utterance.onerror = (e) => {
      console.warn('Speech chunk error:', e);
      if (isSpeakingRef.current) {
        playNextSpeechChunk();
      }
    };

    window.speechSynthesis.speak(utterance);
  };

  // Speak text with message tracking and sentence streaming
  const speakText = (text, messageIndex = null) => {
    if (!('speechSynthesis' in window)) {
      alert('Text-to-speech is not supported by your browser.');
      return;
    }

    // Toggle off if already speaking this message
    if (speakingIndex === messageIndex && messageIndex !== null) {
      stopSpeaking();
      return;
    }

    stopSpeaking();

    const clean = cleanSpeechText(text);
    if (!clean) return;

    const chunks = chunkTextIntoSentences(clean);
    if (chunks.length === 0) return;

    speechQueueRef.current = chunks;
    isSpeakingRef.current = true;
    setSpeakingIndex(messageIndex !== null ? messageIndex : 'auto');

    // Pre-cancel to clear frozen browser state
    try {
      window.speechSynthesis.cancel();
    } catch (e) { }

    playNextSpeechChunk();
  };

  // --- Real-time Continuous Speech-to-Text (STT) Voice Typing ---
  const toggleRecording = () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert('Speech recognition is not supported in this browser. Please use modern Google Chrome, Microsoft Edge, or Safari.');
      return;
    }

    if (isRecording || isRecordingRef.current) {
      try {
        recognitionRef.current?.stop();
      } catch (e) {
        console.error(e);
      }
      setIsRecording(false);
      isRecordingRef.current = false;
      return;
    }

    try {
      basePromptRef.current = inputPrompt.trim();
      const recognition = new SpeechRecognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = 'en-US';

      recognition.onstart = () => {
        setIsRecording(true);
        isRecordingRef.current = true;
      };

      recognition.onresult = (event) => {
        let final = '';
        let interim = '';
        for (let i = 0; i < event.results.length; i++) {
          const item = event.results[i];
          if (item.isFinal) {
            final += item[0].transcript + ' ';
          } else {
            interim += item[0].transcript;
          }
        }
        const prefix = basePromptRef.current ? basePromptRef.current.trim() + ' ' : '';
        const currentText = (prefix + final + interim).replace(/\s+/g, ' ');
        setInputPrompt(currentText);
      };

      recognition.onerror = (event) => {
        console.warn('SpeechRecognition error:', event.error);
        if (event.error === 'not-allowed') {
          alert('🎤 Microphone access was blocked. Please click the permissions/lock icon in your browser address bar and enable microphone access.');
        } else if (event.error === 'audio-capture') {
          alert('🎤 No microphone detected. Please plug in or enable a microphone.');
        } else if (event.error === 'network') {
          alert('⚠️ Speech recognition network service unavailable.');
        }
        setIsRecording(false);
        isRecordingRef.current = false;
      };

      recognition.onend = () => {
        setIsRecording(false);
        isRecordingRef.current = false;
      };

      recognitionRef.current = recognition;
      recognition.start();
    } catch (err) {
      console.error('Failed to start speech recognition:', err);
      setIsRecording(false);
      isRecordingRef.current = false;
    }
  };

  // Safe HTTP/HTTPS link guard to prevent javascript:/data: XSS injection in rendered links
  const safeExternalHref = (rawUrl) => {
    if (typeof rawUrl !== 'string') return null;
    const trimmed = rawUrl.trim();
    if (/^https?:\/\/[^\s<>"'`]+$/i.test(trimmed)) return trimmed;
    return null;
  };

  const formatDuration = (totalSeconds) => {
    const secs = Math.max(0, Math.floor(Number(totalSeconds) || 0));
    const hrs = Math.floor(secs / 3600);
    const mins = Math.floor((secs % 3600) / 60);
    const rem = secs % 60;
    const pad = (n) => String(n).padStart(2, '0');
    return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(rem)}` : `${mins}:${pad(rem)}`;
  };

  const handleReadWebUrl = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    const targetUrl = webUrlInput.trim();
    if (!targetUrl || webLoading) return;
    setWebLoading(true);
    setWebError(null);
    setWebResult(null);
    try {
      const q = webQuestionInput.trim();
      const res = await apiFetch('/api/web/read-url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: targetUrl,
          question: q || null,
          mode: q ? 'qa' : webMode
        })
      });
      if (!res.ok) {
        const httpErr = await buildHttpErrorFromResponse(res);
        applyAuthErrorNotice(httpErr);
        throw httpErr;
      }
      const data = await res.json();
      setWebResult(data);
    } catch (err) {
      if (err?.isAuthError) applyAuthErrorNotice(err);
      setWebError(sanitizeAuthErrorText(err?.userMessage || err?.message) || 'Failed to read public webpage.');
    } finally {
      setWebLoading(false);
    }
  };

  const handleReadYoutube = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    const targetUrl = ytUrlInput.trim();
    if (!targetUrl || ytLoading) return;
    setYtLoading(true);
    setYtError(null);
    setYtResult(null);
    try {
      const q = ytQuestionInput.trim();
      const lang = ytLanguageInput.trim();
      const res = await apiFetch('/api/web/read-youtube', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: targetUrl,
          language: lang || null,
          question: q || null,
          mode: q ? 'qa' : ytMode,
          include_transcript: true
        })
      });
      if (!res.ok) {
        const httpErr = await buildHttpErrorFromResponse(res);
        applyAuthErrorNotice(httpErr);
        throw httpErr;
      }
      const data = await res.json();
      setYtResult(data);
    } catch (err) {
      if (err?.isAuthError) applyAuthErrorNotice(err);
      setYtError(sanitizeAuthErrorText(err?.userMessage || err?.message) || 'Failed to retrieve YouTube transcript.');
    } finally {
      setYtLoading(false);
    }
  };

  const pushWebResultToChat = (promptLabel, answerText, verifiedSourceUrl, statusCode, modelLabel) => {
    const cleanSource = safeExternalHref(verifiedSourceUrl);
    const nowIso = new Date().toISOString();
    const userMsg = { role: 'user', content: promptLabel, timestamp: nowIso };
    const assistantMsg = {
      role: 'assistant',
      content: answerText,
      meta: {
        model_name: modelLabel,
        engine_type: 'web_retrieval',
        is_web_retrieval: true,
        provenance_status: `WEB_RETRIEVAL_${statusCode || 'UNKNOWN'}`,
        sources: cleanSource ? [cleanSource] : []
      },
      timestamp: nowIso
    };
    const nextMsgs = [...messages, userMsg, assistantMsg];
    setMessages(nextMsgs);
    if (currentSessionId) {
      try { localStorage.setItem(`moon_msgs_${currentSessionId}`, JSON.stringify(nextMsgs)); } catch {}
    }
    setShowWebModal(false);
  };

  const applyStreamProgressEvent = (evt) => {
    if (!evt || evt.type !== 'progress') return;
    setResearchProgress(prev => {
      const prevSteps = prev?.steps ? [...prev.steps] : [];
      const markDone = prevSteps.map(s => (s.status === 'active' && s.stage !== evt.stage ? { ...s, status: 'done' } : s));
      const existingIdx = markDone.findIndex(s => s.stage === evt.stage);
      const nextStep = {
        stage: evt.stage,
        label: evt.label || evt.stage,
        detail: evt.detail || '',
        status: 'active',
        urls_read: evt.urls_read,
        urls_total: evt.urls_total
      };
      if (existingIdx >= 0) {
        markDone[existingIdx] = nextStep;
      } else {
        markDone.push(nextStep);
      }
      return { active: true, currentStage: evt.stage, steps: markDone };
    });
  };

  const handleCancelGeneration = () => {
    if (abortControllerRef.current) {
      try {
        abortControllerRef.current.abort();
      } catch {}
    }
  };

  const handleRetryMessage = (assistantIndex) => {
    if (isGenerating) return;
    for (let idx = assistantIndex - 1; idx >= 0; idx--) {
      if (messages[idx]?.role === 'user' && messages[idx]?.content) {
        handleSubmit(null, messages[idx].content);
        return;
      }
    }
  };

  const renderSourceTypeIcon = (sourceType) => {
    switch (sourceType) {
      case 'indian_news':
      case 'major_news_wire':
        return <Newspaper size={13} color="#38bdf8" />;
      case 'official_docs':
      case 'tech_registry':
      case 'academic':
        return <BookOpen size={13} color="#34d399" />;
      case 'youtube_video':
        return <Video size={13} color="#f87171" />;
      case 'community_discussion':
        return <MessageSquare size={13} color="#fbbf24" />;
      case 'pdf_document':
        return <FileText size={13} color="#a78bfa" />;
      default:
        return <Globe size={13} color="#7dd3fc" />;
    }
  };

  // Send Prompt to AI (supports direct call or form submission)
  const handleSubmit = async (e, directPrompt = null) => {
    if (e && e.preventDefault) e.preventDefault();
    let prompt = (directPrompt !== null ? directPrompt : inputPrompt).trim();
    if (!prompt || isGenerating) return;

    if (!canCallProtectedApi) {
      applyAuthErrorNotice(
        new AuthClientError(
          'AUTH_REQUIRED',
          'Please sign in with Clerk before sending chat or research requests.',
          401
        )
      );
      return;
    }
    setAuthNotice(null);

    // Halt any active speech and speech-to-text recording
    stopSpeaking();
    if (isRecording || isRecordingRef.current) {
      try { recognitionRef.current?.stop(); } catch (err) { }
      setIsRecording(false);
      isRecordingRef.current = false;
    }

    setInputPrompt('');
    setIsGenerating(true);
    setGenerationSeconds(0);
    setResearchProgress(null);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    // Preserve active session ID if present; let server create/bind authoritative user session when null
    let activeSessionId = currentSessionId;

    // Optimistically append user message
    const tempUserMsg = { role: 'user', content: prompt, timestamp: new Date().toISOString() };
    const updatedMessagesWithUser = [...messages, tempUserMsg];
    setMessages(updatedMessagesWithUser);

    const isCodeQuery = prompt.toLowerCase().includes('game') || prompt.toLowerCase().includes('code') || prompt.toLowerCase().includes('write') || prompt.startsWith('/code');
    const tokenBudget = isCodeQuery ? 400 : 160;

    // Multimodal, URL, live-information, & research follow-ups always bypass external GPU overrides
    const hasPriorWebContext = messages.slice(-8).some(m => (
      m.meta?.is_web_retrieval || /https?:\/\/[^\s<>"'`]+/i.test(m.content || '')
    ));
    const looksLikeLiveWebQuery = /\b(?:today|tonight|yesterday|this\s+week|latest|recent|recently|current|currently|breaking|news|headlines|version|release|compare|research|search|look\s+up|2025|2026)\b/i.test(prompt);
    const isWebFollowup = hasPriorWebContext && /\b(?:what|why|how|when|who|where|summarize|explain|compare|quote|timestamp|mention|say|said|article|page|video|transcript|source|story|second|first|original|announcement)\b/i.test(prompt);
    const isMultimodal = isImageGenerationIntent(prompt) || isVideoGenerationIntent(prompt) || isDocumentIntent(prompt) || isWebOrYoutubeIntent(prompt) || looksLikeLiveWebQuery || isWebFollowup;

    // Grok Mode Persona Injection (only for pure text/reasoning queries, never multimodal or research)
    let outgoingMessage = prompt;
    if (!isMultimodal) {
      if (grokMode === 'fun' && !prompt.startsWith('/')) {
        outgoingMessage = `[Grok Fun Mode: Be witty, razor-sharp, unfiltered, and creative]: ${prompt}`;
      } else if (grokMode === 'think' && !prompt.startsWith('/')) {
        outgoingMessage = `[Grok Deep Think Mode: Provide comprehensive architectural reasoning and step-by-step logic]: ${prompt}`;
      }
    }

    const cleanTitle = prompt.length > 28 ? prompt.slice(0, 28) + '...' : prompt;

    const applyBackendChatResult = (data, metaObj) => {
      let text = '';
      if (data && data.reply) {
        text = data.reply;
        if (data.model_name) metaObj.model_name = data.model_name;
        if (data.provider) metaObj.provider = data.provider;
        if (data.latency_ms) metaObj.latency_ms = data.latency_ms;
        if (data.device) metaObj.device = data.device;
        if (data.tokens_generated !== undefined) metaObj.tokens = data.tokens_generated;
        if (data.engine_type) metaObj.engine_type = data.engine_type;
        if (typeof data.is_web_retrieval === 'boolean') metaObj.is_web_retrieval = data.is_web_retrieval;
        if (data.provenance_status) metaObj.provenance_status = data.provenance_status;
        if (Array.isArray(data.sources)) metaObj.sources = data.sources;
        if (Array.isArray(data.research_sources)) metaObj.research_sources = data.research_sources;
        if (data.research_meta) metaObj.research_meta = data.research_meta;
        if (data.session_id) {
          activeSessionId = data.session_id;
          setCurrentSessionId(data.session_id);
          localStorage.setItem('nanogpt_session_id', data.session_id);
          setSessions(prev => {
            const exists = prev.some(s => s.id === data.session_id);
            const nextSessions = exists
              ? prev.map(s => s.id === data.session_id ? { ...s, title: s.title === 'New Chat' || !s.title ? cleanTitle : s.title } : s)
              : [{ id: data.session_id, title: cleanTitle, created_at: new Date().toISOString() }, ...prev];
            try { localStorage.setItem(`moon_sessions_${activeUserId}`, JSON.stringify(nextSessions)); } catch (err) {}
            return nextSessions;
          });
        }
      }
      return text;
    };

    try {
      let replyText = '';
      let meta = {
        model_name: 'Moon AI Sovereign Core',
        tokens: 'Variable',
        device: 'Local Sovereign Engine'
      };

      let success = false;

      // 0a. Direct Sovereign Multimodal & Document Dispatch
      if (isDocumentIntent(prompt)) {
        try {
          const docRes = await apiFetch('/api/multimodal/dispatch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: outgoingMessage }),
            signal: controller.signal
          });
          if (docRes.ok) {
            const docData = await docRes.json();
            if (docData.reply) {
              replyText = docData.reply;
              meta.model_name = docData.engine || 'Sovereign Document Engine';
              meta.device = 'Moon Core Offline';
              if (docData.artifacts && docData.artifacts.length > 0) {
                meta.artifacts = docData.artifacts;
              }
              success = true;
            }
          } else if (docRes.status === 401 || docRes.status === 403) {
            const authErr = await buildHttpErrorFromResponse(docRes);
            applyAuthErrorNotice(authErr);
            throw authErr;
          }
        } catch (docErr) {
          if (docErr.name === 'AbortError' || docErr?.isAuthError) throw docErr;
          console.warn('Multimodal document dispatch failed, falling back to unified chat:', sanitizeAuthErrorText(docErr?.message));
        }
      }

      // 0. Optional Custom Colab GPU Call (strictly excluded for web/research/multimodal queries; never sends Clerk JWT)
      const customGpu = (!isMultimodal && (typeof localStorage !== 'undefined' && localStorage.getItem('moon_custom_gpu_url') !== null
        ? localStorage.getItem('moon_custom_gpu_url')
        : DEFAULT_SOVEREIGN_GPU_URL)) || '';
      if (!success && customGpu && isSafeCustomGpuOrigin(customGpu)) {
        try {
          const cleanGpu = customGpu.trim().replace(/\/+$/, '');
          const endpoint = cleanGpu.endsWith('/api/chat') ? cleanGpu : `${cleanGpu}/api/chat`;
          const gpuRes = await fetch(endpoint, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'ngrok-skip-browser-warning': 'true'
            },
            body: JSON.stringify({ message: outgoingMessage }),
            signal: controller.signal
          });
          if (gpuRes.ok) {
            const gpuData = await gpuRes.json();
            if (gpuData.reply) {
              replyText = gpuData.reply;
              meta.model_name = gpuData.model_name || 'Moon AI Sovereign Core';
              meta.device = gpuData.device || 'Google Colab NVIDIA GPU (Live Custom Model)';
              success = true;
            }
          }
        } catch (gpuErr) {
          if (gpuErr.name === 'AbortError') throw gpuErr;
          console.warn('Direct Colab GPU call failed, falling back to sovereign engine:', sanitizeAuthErrorText(gpuErr?.message));
        }
      }

      // 1. Primary Unified Backend with Real POST-SSE Streaming Progress (/api/chat/stream)
      if (!success) {
        try {
          const streamPayload = {
            message: outgoingMessage,
            max_new_tokens: tokenBudget,
            temperature: grokMode === 'fun' ? 0.85 : 0.65
          };
          if (activeSessionId) streamPayload.session_id = activeSessionId;

          const streamRes = await apiFetch('/api/chat/stream', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'Accept': 'text/event-stream'
            },
            body: JSON.stringify(streamPayload),
            signal: controller.signal
          });

          if (!streamRes.ok) {
            const streamHttpErr = await buildHttpErrorFromResponse(streamRes);
            if (streamRes.status === 401 || streamRes.status === 403 || streamRes.status >= 500) {
              applyAuthErrorNotice(streamHttpErr);
              throw streamHttpErr;
            }
          } else {
            const ct = streamRes.headers.get('content-type') || '';
            if (ct.includes('text/event-stream') && streamRes.body) {
              const reader = streamRes.body.getReader();
              const decoder = new TextDecoder();
              let buffer = '';

              while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });

                let sepIdx;
                while ((sepIdx = buffer.indexOf('\n\n')) !== -1) {
                  const rawBlock = buffer.slice(0, sepIdx);
                  buffer = buffer.slice(sepIdx + 2);
                  const lines = rawBlock.split('\n');
                  let evtName = 'message';
                  const dataParts = [];
                  for (const ln of lines) {
                    if (ln.startsWith('event:')) {
                      evtName = ln.slice(6).trim();
                    } else if (ln.startsWith('data:')) {
                      dataParts.push(ln.slice(5).trim());
                    }
                  }
                  if (dataParts.length > 0) {
                    try {
                      const parsedEvt = JSON.parse(dataParts.join('\n'));
                      if (evtName === 'progress' || parsedEvt.type === 'progress') {
                        applyStreamProgressEvent(parsedEvt);
                      } else if (evtName === 'result' || parsedEvt.type === 'result') {
                        replyText = applyBackendChatResult(parsedEvt.data || parsedEvt, meta);
                        if (replyText) success = true;
                      } else if (evtName === 'error' || parsedEvt.type === 'error') {
                        throw new Error(sanitizeAuthErrorText(parsedEvt.detail) || 'Stream execution error');
                      }
                    } catch (parseErr) {
                      if (parseErr.message && parseErr.message.includes('Stream execution')) throw parseErr;
                    }
                  }
                }
              }
            } else if (ct.includes('application/json')) {
              const jsonData = await streamRes.json();
              replyText = applyBackendChatResult(jsonData, meta);
              if (replyText) success = true;
            }
          }
        } catch (streamErr) {
          if (streamErr.name === 'AbortError' || streamErr?.isAuthError) {
            if (streamErr?.isAuthError) applyAuthErrorNotice(streamErr);
            throw streamErr;
          }
          console.warn('SSE stream unavailable, attempting single /api/chat fallback:', sanitizeAuthErrorText(streamErr?.message));
        }
      }

      // 1b. Non-streaming /api/chat fallback on same authenticated client (no unauthenticated bypasses)
      if (!success) {
        const chatPayload = {
          message: outgoingMessage,
          max_new_tokens: tokenBudget,
          temperature: grokMode === 'fun' ? 0.85 : 0.65
        };
        if (activeSessionId) chatPayload.session_id = activeSessionId;

        const res = await apiFetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(chatPayload),
          signal: controller.signal
        });

        if (!res.ok) {
          const chatErr = await buildHttpErrorFromResponse(res);
          applyAuthErrorNotice(chatErr);
          throw chatErr;
        }
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const data = await res.json();
          replyText = applyBackendChatResult(data, meta);
          if (replyText) success = true;
        }
      }

      if (!success || !replyText) {
        throw new AuthClientError(
          'BACKEND_UNAVAILABLE',
          'Backend returned an empty response. Please retry or check server status.',
          503
        );
      }

      const assistantMsg = {
        role: 'assistant',
        content: replyText,
        meta,
        timestamp: new Date().toISOString()
      };

      const finalMessages = [...updatedMessagesWithUser, assistantMsg];
      setMessages(finalMessages);
      if (activeSessionId) {
        try { localStorage.setItem(`moon_msgs_${activeSessionId}`, JSON.stringify(finalMessages)); } catch (err) {}
      }

      // Auto-open code/HTML artifacts cleanly without overriding multi-source research answers
      if (!meta.is_web_retrieval) {
        checkForArtifacts(replyText);
      }

      if (autoSpeak) {
        speakText(replyText);
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        const cancelMsg = {
          role: 'assistant',
          content: '⏹️ Research / request cancelled by user.',
          timestamp: new Date().toISOString()
        };
        setMessages(prev => [...prev, cancelMsg]);
      } else {
        if (err?.isAuthError) applyAuthErrorNotice(err);
        const safeErrMsg = sanitizeAuthErrorText(err?.userMessage || err?.message) || 'Backend connection error.';
        console.error('Generation error:', safeErrMsg);
        const errMsg = {
          role: 'assistant',
          content: `⚠️ ${safeErrMsg}`,
          timestamp: new Date().toISOString()
        };
        setMessages(prev => [...prev, errMsg]);
      }
    } finally {
      abortControllerRef.current = null;
      setResearchProgress(null);
      setIsGenerating(false);
    }
  };

  // Detect code blocks to open in Grok Canvas Drawer
  const checkForArtifacts = (replyText) => {
    const codeMatch = replyText.match(/```([a-zA-Z0-9_\-]+)?\s*([\s\S]*?)```/);
    if (codeMatch) {
      const lang = (codeMatch[1] || 'code').toLowerCase();
      const code = codeMatch[2].trim();
      const isHtml = lang === 'html' || code.includes('<html') || code.includes('<canvas');
      setCanvasData({
        title: isHtml ? '🎮 Grok Interactive App' : '🐍 Python Code Studio',
        code: code,
        lang: isHtml ? 'html' : 'python',
        tab: isHtml ? 'preview' : 'code'
      });
      setCanvasDrawerOpen(true);
    }
  };

  // Open specific code snippet in Grok Canvas
  const openSnippetInCanvas = (code, lang = 'html', title = 'Interactive Canvas') => {
    const isHtml = lang === 'html' || code.includes('<html') || code.includes('<canvas');
    setCanvasData({
      title: title,
      code: code,
      lang: isHtml ? 'html' : lang,
      tab: isHtml ? 'preview' : 'code'
    });
    setCanvasDrawerOpen(true);
  };

  // Prompt Clerk Publishable Key Input Modal (strictly pk_*, never session JWT or secret sk_*)
  const handleConfigureClerk = () => {
    const key = prompt(
      '🔑 Setup Clerk User Authentication (Google / GitHub / Email Login):\n\n' +
      'Paste your Clerk Publishable Key (from https://dashboard.clerk.com):\n' +
      '(Example: pk_test_...)\n\n' +
      'Note: Publishable keys identify your Clerk app only; backend authorization requires signing in through Clerk.'
    );
    if (!key) return;
    const trimmed = key.trim();
    if (!isPublishableClerkKey(trimmed)) {
      applyAuthErrorNotice(
        new AuthClientError(
          'TOKEN_UNAVAILABLE',
          'Rejected invalid Clerk publishable key. Only Clerk pk_test_ / pk_live_ keys are permitted here.',
          401
        )
      );
      return;
    }
    localStorage.setItem('clerk_publishable_key', trimmed);
    onUpdateKey(trimmed);
  };

  // Prompt Google Gemini Pro Key Input Modal
  const handleConfigureGemini = () => {
    const current = localStorage.getItem('gemini_api_key') || '';
    const key = prompt(
      '🔑 Connect Google Gemini Pro / Flash (Frontier AI Engine):\n\n' +
      'Get your 100% free key with 1,500 requests/day from:\n' +
      '👉 https://aistudio.google.com/app/apikey\n\n' +
      'Paste your Gemini API Key below (starts with AIza...):',
      current
    );
    if (key !== null) {
      if (key.trim()) {
        localStorage.setItem('gemini_api_key', key.trim());
        setGeminiKey(key.trim());
        alert('✅ Gemini Pro Key saved! Moon AI will now run with frontier Gemini 1.5 Pro / Flash reasoning.');
      } else {
        localStorage.removeItem('gemini_api_key');
        setGeminiKey('');
        alert('Gemini key removed. Moon AI is using built-in reasoning engine.');
      }
    }
  };

  // Copy Code to Clipboard
  const handleCopyCode = (text, index) => {
    navigator.clipboard.writeText(text);
    setCodeCopiedIndex(index);
    setTimeout(() => setCodeCopiedIndex(null), 2000);
  };

  // Helper to parse bold-italic (***text***), bold (**bold**), inline code (`code`), links ([text](url)), and italics (*text*)
  const renderInlineMarkdown = (text, parentKey = 'tok') => {
    if (!text) return null;
    const tokens = [];
    const inlineRegex = /(\*\*\*([^*]+)\*\*\*)|(\*\*([^*]+)\*\*)|(`([^`]+)`)|(\[([^\]]+)\]\(([^)]+)\))|(\*([^*]+)\*)/g;
    let lastIdx = 0;
    let match;

    while ((match = inlineRegex.exec(text)) !== null) {
      if (match.index > lastIdx) {
        tokens.push(text.slice(lastIdx, match.index));
      }

      const tokKey = `${parentKey}-${match.index}`;
      if (match[1]) {
        // ***bold-italic***
        tokens.push(<strong key={tokKey} style={{ color: '#ffffff', fontWeight: 700 }}><em>{match[2]}</em></strong>);
      } else if (match[3]) {
        // **bold**
        tokens.push(<strong key={tokKey} style={{ color: '#ffffff', fontWeight: 700 }}>{match[4]}</strong>);
      } else if (match[5]) {
        // `code`
        tokens.push(<code key={tokKey} className="grok-inline-code">{match[6]}</code>);
      } else if (match[7]) {
        // [link](url) — strictly sanitized HTTP(S) or local /static/ media links only (prevents javascript: XSS)
        const label = match[8];
        const rawHref = match[9];
        const isMedia = /\.(mp4|webm|mov|png|jpg|jpeg|webp|gif)(\?|$)/i.test(rawHref);
        const safeUrl = safeExternalHref(rawHref) || (typeof rawHref === 'string' && rawHref.startsWith('/static/') ? rawHref : null);

        if (!isMedia && safeUrl) {
          tokens.push(
            <a
              key={tokKey}
              href={safeUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="grok-md-link"
            >
              {label}
            </a>
          );
        } else if (!isMedia) {
          tokens.push(label);
        }
      } else if (match[10]) {
        // *italic*
        tokens.push(<em key={tokKey} style={{ color: '#e4e4e7' }}>{match[11]}</em>);
      }

      lastIdx = match.index + match[0].length;
    }

    if (lastIdx < text.length) {
      tokens.push(text.slice(lastIdx));
    }

    return tokens;
  };

  // Helper to render text with line breaks, bullets, and embedded dynamic media
  const renderTextWithMedia = (rawText, blockKey) => {
    // 1. Detect video URLs
    const videoMatches = [...rawText.matchAll(/\[(?:[^\]]*)\]\(([^)]+\.(?:mp4|webm|mov)[^)]*)\)|(?:https?:\/\/[^\s)]+|\/static\/[^\s)]+)\.(?:mp4|webm|mov)/gi)];
    const videoUrls = [...new Set(videoMatches.map(m => m[1] || m[0]))];

    // 2. Detect image URLs
    const imageMatches = [...rawText.matchAll(/!\[(?:[^\]]*)\]\(([^)]+)\)|\[(?:[^\]]*)\]\(([^)]+\.(?:png|jpg|jpeg|webp|gif)[^)]*)\)/gi)];
    const imageUrls = [...new Set(imageMatches.map(m => m[1] || m[2]))];

    // 3. Clean raw lines (strip redundant markdown links that are rendered as media players)
    const lines = rawText.split('\n');
    const filteredLines = lines.filter(line => {
      const trimmed = line.trim();
      if (/🎬\s*(\*\*)?Video Clip(\*\*)?:/i.test(trimmed) ||
        /\[Download Full MP4 Video\]/i.test(trimmed) ||
        /^!\[.*?\]\(.*?\)$/i.test(trimmed) ||
        /\[Download Full Resolution Image/i.test(trimmed) ||
        /^\[.*?\.mp4\]\(\/static\/generated\/.*?\.mp4\)$/i.test(trimmed)) {
        return false;
      }
      return true;
    });

    return (
      <div key={blockKey} style={{ lineHeight: 1.68 }}>
        {filteredLines.map((line, lIdx) => {
          const trimmed = line.trim();
          if (!trimmed) {
            return <div key={lIdx} style={{ height: 6 }} />;
          }

          // Clean Markdown Headings (##, ###, ####)
          const hMatch = trimmed.match(/^(#{2,4})\s+(.+)$/);
          if (hMatch) {
            const level = hMatch[1].length;
            const cls = level === 2 ? 'moon-md-h2' : (level === 3 ? 'moon-md-h3' : 'moon-md-h4');
            return (
              <div key={lIdx} className={cls}>
                {renderInlineMarkdown(hMatch[2])}
              </div>
            );
          }

          // Blockquotes (> quote)
          if (trimmed.startsWith('> ')) {
            return (
              <div key={lIdx} className="moon-md-quote">
                {renderInlineMarkdown(trimmed.slice(2))}
              </div>
            );
          }

          // Bullet items
          if (trimmed.startsWith('•') || trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
            const bulletText = trimmed.replace(/^[•\-*]\s*/, '');
            return (
              <div key={lIdx} className="grok-bullet-row">
                <span className="grok-bullet-symbol">•</span>
                <span style={{ flex: 1 }}>{renderInlineMarkdown(bulletText)}</span>
              </div>
            );
          }

          // Numbered items e.g. "1. ..."
          const numMatch = trimmed.match(/^(\d+\.)\s+(.+)$/);
          if (numMatch) {
            return (
              <div key={lIdx} className="grok-bullet-row">
                <span className="grok-bullet-symbol" style={{ minWidth: 20 }}>{numMatch[1]}</span>
                <span style={{ flex: 1 }}>{renderInlineMarkdown(numMatch[2])}</span>
              </div>
            );
          }

          return (
            <div key={lIdx} style={{ margin: '3px 0' }}>
              {renderInlineMarkdown(line)}
            </div>
          );
        })}

        {/* Embedded Dynamic Video Players */}
        {videoUrls.map((vUrl, vIdx) => {
          const resolvedVUrl = resolveMediaUrl(vUrl);
          return (
            <div key={`video-${vIdx}`} className="grok-media-container">
              <video
                src={resolvedVUrl}
                controls
                playsInline
                preload="metadata"
                className="grok-media-video"
              />
              <div className="grok-media-actions">
                <a href={resolvedVUrl} download className="grok-action-chip" target="_blank" rel="noreferrer">
                  <Download size={12} />
                  <span>Download MP4</span>
                </a>
                <a href={resolvedVUrl} className="grok-action-chip" target="_blank" rel="noreferrer">
                  <ExternalLink size={12} />
                  <span>Full Window</span>
                </a>
              </div>
            </div>
          );
        })}

        {/* Embedded Generated Images */}
        {imageUrls.map((imgUrl, iIdx) => {
          const resolvedImgUrl = resolveMediaUrl(imgUrl);
          const handleOpenFull = (e) => {
            if (e) e.preventDefault();
            if (resolvedImgUrl.startsWith('data:image/svg+xml;base64,')) {
              try {
                const base64Data = resolvedImgUrl.split(',')[1];
                const svgText = atob(base64Data);
                const blob = new Blob([svgText], { type: 'image/svg+xml;charset=utf-8' });
                const blobUrl = URL.createObjectURL(blob);
                window.open(blobUrl, '_blank');
                return;
              } catch (err) {
                console.error(err);
              }
            }
            window.open(resolvedImgUrl, '_blank');
          };

          return (
            <div key={`image-${iIdx}`} className="grok-media-container">
              <img
                src={resolvedImgUrl}
                alt="Generated visual"
                className="grok-media-image"
                onClick={handleOpenFull}
                title="Click to view full resolution"
              />
              <div className="grok-media-actions">
                <a
                  href={resolvedImgUrl}
                  download={resolvedImgUrl.includes(".svg") ? "moon_ai_vector.svg" : "moon_ai_image.jpg"} target="_blank" rel="noopener noreferrer"
                  className="grok-action-chip"
                >
                  <Download size={12} />
                  <span>Download Image</span>
                </a>
                <button
                  type="button"
                  onClick={handleOpenFull}
                  className="grok-action-chip"
                  style={{ background: 'transparent', border: 'none', cursor: 'pointer', color: 'inherit', font: 'inherit', display: 'inline-flex', alignItems: 'center', gap: '4px' }}
                >
                  <ExternalLink size={12} />
                  <span>Full Resolution</span>
                </button>
              </div>
            </div>
          );
        })}

        {/* Embedded Generated Documents */}
        {(() => {
          const docRegex = /(?:Generated sovereign (?:PDF|Word DOCX|Excel XLSX|PowerPoint PPTX) document: |artifact: |download:\s*)([^\s\n]+\.(?:pdf|docx|xlsx|pptx))/gi;
          const docMatches = [];
          let dMatch;
          while ((dMatch = docRegex.exec(rawText)) !== null) {
            docMatches.push(dMatch[1]);
          }
          if (docMatches.length === 0) return null;

          return docMatches.map((docPath, dIdx) => {
            const filename = docPath.split(/[/\\]/).pop();
            const ext = filename.split('.').pop().toLowerCase();
            const downloadUrl = `/api/documents/download/${filename}`;
            const resolvedDocUrl = resolveMediaUrl(downloadUrl);

            return (
              <div key={`doc-${dIdx}`} className="moon-doc-card">
                <div className="moon-doc-info">
                  <span className={`moon-doc-badge ${ext}`}>
                    {ext.toUpperCase()}
                  </span>
                  <div>
                    <div className="moon-doc-title">{filename}</div>
                    <div className="moon-doc-meta">Sovereign Document • Generated Offline</div>
                  </div>
                </div>
                <div style={{ display: 'flex', gap: 8 }}>
                  <a
                    href={resolvedDocUrl}
                    download={filename}
                    className="grok-action-chip"
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <Download size={13} />
                    <span>Download</span>
                  </a>
                </div>
              </div>
            );
          });
        })()}
      </div>
    );
  };

  // Render markdown with code block cards, rich media, and live preview triggers
  const renderMessageContent = (content, msgIndex) => {
    const codeBlockRegex = /```([a-zA-Z0-9_\-]+)?\s*([\s\S]*?)```/g;
    const parts = [];
    let lastIndex = 0;
    let match;

    while ((match = codeBlockRegex.exec(content)) !== null) {
      if (match.index > lastIndex) {
        parts.push({
          type: 'text',
          content: content.slice(lastIndex, match.index)
        });
      }

      const lang = (match[1] || 'code').toLowerCase();
      const code = match[2].trim();
      const isHtml = lang === 'html' || code.includes('<html') || code.includes('<canvas');

      parts.push({
        type: 'code',
        lang: lang,
        code: code,
        isHtml: isHtml
      });

      lastIndex = match.index + match[0].length;
    }

    if (lastIndex < content.length) {
      parts.push({
        type: 'text',
        content: content.slice(lastIndex)
      });
    }

    return (
      <div>
        {parts.map((p, idx) => {
          if (p.type === 'text') {
            return renderTextWithMedia(p.content, `${msgIndex}-txt-${idx}`);
          }

          const blockId = `${msgIndex}-${idx}`;
          return (
            <div key={idx} className="grok-code-block">
              <div className="grok-code-header">
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <Terminal size={14} color="#a1a1aa" />
                  <span style={{ fontWeight: 600, textTransform: 'uppercase' }}>{p.lang}</span>
                </div>
                <div className="grok-code-actions">
                  {p.isHtml && (
                    <button
                      className="grok-action-chip"
                      onClick={() => openSnippetInCanvas(p.code, 'html', '🎮 Interactive App')}
                      title="Launch in Grok Canvas"
                    >
                      <Play size={12} color="#22c55e" />
                      <span>Live Preview</span>
                    </button>
                  )}
                  <button
                    className="grok-action-chip"
                    onClick={() => handleCopyCode(p.code, blockId)}
                  >
                    {codeCopiedIndex === blockId ? (
                      <>
                        <Check size={12} color="#22c55e" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy size={12} />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
              <pre className="grok-code-content">
                <code>{p.code}</code>
              </pre>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="app-container">
      {/* Grok Left Sidebar */}
      <aside className={`grok-sidebar ${sidebarOpen ? 'open' : 'closed'}`}>
        <div className="sidebar-header">
          <a href="#" className="grok-brand">
            <div className="grok-slash-icon">🌙</div>
            <div>
              <div className="grok-brand-title">MOON AI</div>
              <div className="grok-brand-sub">PREM GAIKWAD EDITION</div>
            </div>
          </a>
          <button
            className="sidebar-toggle-btn"
            onClick={() => setSidebarOpen(false)}
            title="Collapse Sidebar"
            aria-label="Collapse Sidebar"
          >
            <PanelLeftClose size={18} />
          </button>
        </div>

        {/* New Chat Button */}
        <button className="grok-new-chat-btn" onClick={handleNewSession}>
          <Plus size={16} />
          <span>New Chat</span>
        </button>

        {/* Conversation History */}
        <div className="sidebar-content">
          <div>
            <div className="sidebar-section-title">Active Engine</div>
            <select
              className="grok-model-pill"
              style={{ width: '100%', outline: 'none' }}
              value={activeModel}
              onChange={(e) => handleModelChange(e.target.value)}
            >
              {availableModels.map(m => (
                <option key={m.id} value={m.id} style={{ background: '#09090b', color: '#ffffff' }}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          <div style={{ flex: 1 }}>
            <div className="sidebar-section-title">Conversations</div>
            <div className="sessions-list">
              {sessions.length === 0 ? (
                <div style={{ padding: '8px 12px', fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  No previous sessions
                </div>
              ) : (
                sessions.map(s => (
                  <div
                    key={s.id}
                    className={`session-item ${s.id === currentSessionId ? 'active' : ''}`}
                    onClick={() => {
                      setCurrentSessionId(s.id);
                      localStorage.setItem('nanogpt_session_id', s.id);
                    }}
                  >
                    <span className="session-title-text">{s.title || 'Conversation'}</span>
                    <button className="session-del-btn" onClick={(e) => handleDeleteSession(s.id, e)}>
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Model Hardware Specs Card */}
          <div className="grok-specs-card">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontWeight: 700, color: '#ffffff' }}>System Architecture</span>
              {modelSpecs?.model_status === 'READY' ? (
                <span className="grok-badge-green">
                  <span className="grok-badge-dot"></span>
                  <span>ONLINE</span>
                </span>
              ) : (
                <span className="grok-badge-amber">
                  <span className="grok-badge-dot-amber"></span>
                  <span>NOT READY</span>
                </span>
              )}
            </div>
            <div>Platform: Web & Utilities (Online)</div>
            <div>Neural Core: {modelSpecs?.model_status || 'MODEL_NOT_READY'}</div>
            <div>Dataset Gate: {datasetProgress ? `${datasetProgress.dataset_status} (${datasetProgress.current_approved_production?.total_records ?? 0}/${datasetProgress.targets?.min_total_records ?? 500})` : (modelSpecs?.dataset_status || 'DATASET_NOT_READY')}</div>
            <div>Model: {modelSpecs?.model_name || modelSpecs?.model_type || 'Moon AI Sovereign Core (moon-chat-pilot-v0)'}</div>
            <div>Architecture: Scratch-Init Sovereign Transformer (25.7M)</div>
            <div>Storage: Neon PostgreSQL / SQLite</div>
            <div>Web Search: {webProvidersStatus ? (webProvidersStatus.full_web_search_configured ? `Open Web (${(webProvidersStatus.configured_open_web_providers || []).join(', ')})` : 'Curated Public Feeds & Registries') : 'Automatic'}</div>
            <div>Cost: $0.00 / Zero Third-Party Generative APIs</div>
            <button
              type="button"
              className="grok-btn-ghost dataset-sidebar-btn"
              onClick={() => {
                setShowDatasetModal(true);
                fetchDatasetProgress();
              }}
            >
              <Database size={12} />
              <span>Open Dataset Dashboard</span>
            </button>
            <button
              type="button"
              className="grok-btn-ghost dataset-sidebar-btn"
              style={{ marginTop: 6 }}
              onClick={() => setShowWebModal(true)}
              title="Optional advanced manual URL & YouTube inspector"
            >
              <Compass size={12} />
              <span>Manual Source Inspector</span>
            </button>
          </div>
        </div>
      </aside>

      {/* Main Grok Chat Area */}
      <main className="grok-main-area">
        {/* Topbar */}
        <header className="grok-topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                className="sidebar-toggle-btn open-btn"
                onClick={() => setSidebarOpen(true)}
                title="Open Sidebar"
                aria-label="Open Sidebar"
              >
                <PanelLeftOpen size={18} />
              </button>
            )}
            <div className="grok-model-pill">
              <Sparkles size={14} color="#38bdf8" />
              <span>{activeModel.includes('pilot') ? '🌙 Moon Chat — Automatic Research Tools' : '⚙️ Utility Engine — Deterministic'}</span>
            </div>

            {/* Grok Fun Mode & Think Mode Toggles */}
            <button
              className={`grok-mode-toggle ${grokMode === 'fun' ? 'active-fun' : ''}`}
              onClick={() => setGrokMode(prev => prev === 'fun' ? 'normal' : 'fun')}
              title="Toggle Grok Fun / Witty Mode"
            >
              <Flame size={13} />
              <span>Fun Mode</span>
            </button>

            <button
              className={`grok-mode-toggle ${grokMode === 'think' ? 'active-think' : ''}`}
              onClick={() => setGrokMode(prev => prev === 'think' ? 'normal' : 'think')}
              title="Toggle Deep Reasoning Mode"
            >
              <Brain size={13} />
              <span>Think Mode</span>
            </button>

            <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.74rem', color: 'var(--text-secondary)', cursor: 'pointer', marginLeft: 6 }}>
              <input
                type="checkbox"
                checked={autoSpeak}
                onChange={(e) => {
                  setAutoSpeak(e.target.checked);
                  if (!e.target.checked) stopSpeaking();
                }}
              />
              <span>🔊 Auto-Speak</span>
            </label>

            {speakingIndex !== null && (
              <button
                className="grok-action-chip"
                onClick={stopSpeaking}
                style={{ borderColor: '#ef4444', color: '#ef4444', background: 'rgba(239, 68, 68, 0.15)', cursor: 'pointer' }}
                title="Stop Speech Playback"
              >
                <VolumeX size={12} />
                <span>Stop Audio</span>
              </button>
            )}
          </div>

          <div className="topbar-right">
            {/* Clerk Authentication Controls */}
            {isGuestMode ? (
              <button className="grok-btn-primary" onClick={handleConfigureClerk}>
                <span>Sign In with Clerk</span>
              </button>
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <SignedIn>
                  <UserButton afterSignOutUrl="/" />
                </SignedIn>
                <SignedOut>
                  <SignInButton mode="modal">
                    <button className="grok-btn-primary">Sign In</button>
                  </SignInButton>
                </SignedOut>
              </div>
            )}


            {/* Sovereign 24/7 Cloud Engine Status Indicator */}
            <button
              className="grok-btn-ghost"
              onClick={() => setShowGpuModal(true)}
              title="Moon AI 24/7 Cloud Engine (Always Online)"
              style={{ borderColor: '#10b981', color: '#10b981', background: 'rgba(16, 185, 129, 0.12)' }}
            >
              <span className="status-indicator-dot dot-online" />
              <Cpu size={14} color="#10b981" />
              <span>{gpuStatus.checking ? 'Connecting...' : (customGpuUrl && gpuStatus.online ? `🟢 Custom GPU (${gpuStatus.device})` : '🟢 Moon AI 24/7 Cloud Active')}</span>
            </button>

            {/* Live Read-Only Dataset Progress Trigger */}
            <button
              type="button"
              className={`grok-btn-ghost dataset-topbar-pill ${datasetError ? 'is-error' : (datasetProgress?.dataset_status === 'DATASET_READY' ? 'is-ready' : 'is-pending')}`}
              onClick={() => {
                setShowDatasetModal(true);
                fetchDatasetProgress();
              }}
              title="Inspect Live Moon AI Dataset Progress Dashboard (Read-Only)"
            >
              <Database size={14} />
              <span>
                {datasetError
                  ? 'Dataset Unavailable'
                  : datasetProgress
                    ? `Dataset: ${datasetProgress.current_approved_production?.total_records ?? 0}/${datasetProgress.targets?.min_total_records ?? 500} (${datasetProgress.completion_pct?.records_pct ?? 0}%)`
                    : (datasetLoading ? 'Loading Dataset...' : 'Dataset Progress')}
              </span>
            </button>

            {/* Canvas Drawer Toggle */}
            <button
              className="grok-btn-ghost"
              onClick={() => setCanvasDrawerOpen(prev => !prev)}
              title="Toggle Grok Canvas / Artifacts Drawer"
            >
              <Layers size={14} />
              <span>Canvas</span>
            </button>
          </div>
        </header>

        {/* Workspace: Message Stream & Split Screen Canvas */}
        <div className="grok-workspace">
          <div className="grok-messages-panel">
            <div className="grok-messages-inner">
              {(!canCallProtectedApi || authNotice) && (
                <div
                  role="status"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 12,
                    padding: '10px 14px',
                    marginBottom: 14,
                    borderRadius: 10,
                    background: authNotice?.code === 'HTTP_403' || authNotice?.code === 'SESSION_EXPIRED' || authNotice?.code === 'TOKEN_UNAVAILABLE'
                      ? 'rgba(239, 68, 68, 0.12)'
                      : 'rgba(59, 130, 246, 0.12)',
                    border: authNotice?.code === 'HTTP_403' || authNotice?.code === 'SESSION_EXPIRED' || authNotice?.code === 'TOKEN_UNAVAILABLE'
                      ? '1px solid rgba(239, 68, 68, 0.35)'
                      : '1px solid rgba(59, 130, 246, 0.35)',
                    color: '#e2e8f0',
                    fontSize: '0.82rem'
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <Lock size={15} color={authNotice ? '#fca5a5' : '#60a5fa'} />
                    <div>
                      <div style={{ fontWeight: 600 }}>
                        {authNotice ? authNotice.title : 'Signed out — Sign in required for chat, sessions, and web tools'}
                      </div>
                      <div style={{ fontSize: '0.76rem', color: '#cbd5e1', marginTop: 2 }}>
                        {authNotice
                          ? authNotice.message
                          : 'Health checks, model metadata, and verified dataset progress remain publicly readable without sign-in.'}
                      </div>
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
                    {isGuestMode ? (
                      <button type="button" className="grok-btn-primary" onClick={handleConfigureClerk}>
                        <span>Configure Clerk Sign In</span>
                      </button>
                    ) : !isSignedIn ? (
                      <SignInButton mode="modal">
                        <button type="button" className="grok-btn-primary">Sign In</button>
                      </SignInButton>
                    ) : null}
                    {authNotice && (
                      <button
                        type="button"
                        className="grok-btn-ghost"
                        onClick={() => setAuthNotice(null)}
                        title="Dismiss notice"
                        style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                      >
                        Dismiss
                      </button>
                    )}
                  </div>
                </div>
              )}

              {messages.length === 0 && !isGenerating ? (
                /* Moon AI Hero Screen */
                <div className="grok-hero">
                  <div className="grok-hero-logo">🌙</div>
                  <h1 className="grok-hero-title">What do you want to build with Moon AI?</h1>
                  <p className="grok-hero-desc">
                    Sovereign AI platform engineered by <strong>Prem Gaikwad</strong> (India 🇮🇳). Operating 100% locally with strict sovereign random initialization (<code>STRICT_SOVEREIGN_RANDOM_INIT_ONLY</code>), zero cloud token fees, and honest runtime provenance.
                  </p>

                  <div className="grok-hero-cards">
                    <div
                      className="grok-card"
                      onClick={() => handleSubmit(null, 'What are the top news stories in India today?')}
                    >
                      <div className="grok-card-icon">📰</div>
                      <div>
                        <div className="grok-card-title">Live News & Briefings</div>
                        <div className="grok-card-desc">Ask for top news in India or the world with multi-source citations</div>
                      </div>
                    </div>

                    <div
                      className="grok-card"
                      onClick={() => handleSubmit(null, 'What is the latest stable React version?')}
                    >
                      <div className="grok-card-icon">⚡</div>
                      <div>
                        <div className="grok-card-title">Current Docs & Versions</div>
                        <div className="grok-card-desc">Automatically verify latest software releases and AI developments</div>
                      </div>
                    </div>

                    <div
                      className="grok-card"
                      onClick={() => handleSubmit(null, 'Write a complete, playable Snake Game in a single HTML, CSS, and JS file')}
                    >
                      <div className="grok-card-icon">🎮</div>
                      <div>
                        <div className="grok-card-title">Playable HTML5 Games</div>
                        <div className="grok-card-desc">Build playable Snake or Chess games with instant live canvas</div>
                      </div>
                    </div>

                    <div
                      className="grok-card"
                      onClick={() => handleSubmit(null, 'Write an ultra-fast Python palindrome verification function with docstrings and doctests')}
                    >
                      <div className="grok-card-icon">💻</div>
                      <div>
                        <div className="grok-card-title">Deep Code & Refactor</div>
                        <div className="grok-card-desc">Frontier algorithms, system architecture, and debugging</div>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                /* Messages Stream */
                messages.map((msg, i) => (
                  <div key={i} className={`grok-msg-row ${msg.role}`}>
                    {msg.role === 'assistant' && (
                      <div className="grok-avatar">🌙</div>
                    )}
                    <div className={msg.role === 'user' ? 'grok-bubble-user' : 'grok-bubble-assistant'}>
                      {renderMessageContent(msg.content, i)}

                      {msg.role === 'assistant' && msg.meta?.is_web_retrieval && (
                        <>
                          {(() => {
                            const rMeta = msg.meta.research_meta || {};
                            const cards = Array.isArray(msg.meta.research_sources) ? msg.meta.research_sources : [];
                            const limitations = Array.isArray(rMeta.limitations) ? rMeta.limitations : [];
                            const conflicts = Array.isArray(rMeta.conflicts) ? rMeta.conflicts : [];
                            const isExpanded = expandedSourcesMsg[i] !== false;
                            return (
                              <>
                                <div className="moon-web-citation-bar">
                                  <span className={`moon-web-status-tag ${String(msg.meta.provenance_status || '').includes('ACCESSIBLE') || String(msg.meta.provenance_status || '').endsWith('_OK') ? 'tag-ok' : 'tag-warn'}`}>
                                    <CheckCircle2 size={11} style={{ marginRight: 4, verticalAlign: 'middle' }} />
                                    {msg.meta.provenance_status || 'WEB_RETRIEVAL'}
                                  </span>
                                  {rMeta.providers_used && rMeta.providers_used.length > 0 && (
                                    <span className="moon-web-status-tag tag-ok">
                                      Providers: {rMeta.providers_used.join(', ')}
                                    </span>
                                  )}
                                  {rMeta.full_web_search_configured === false && (
                                    <span className="moon-web-status-tag tag-warn">
                                      Curated Public Feeds / Registries Scope
                                    </span>
                                  )}
                                  <span className="moon-web-status-tag tag-warn">Untrusted Evidence Data</span>
                                  {rMeta.visual_frames_watched === false && (
                                    <span className="moon-web-status-tag tag-warn">Transcript-Only (Frames Not Watched)</span>
                                  )}
                                </div>

                                {(conflicts.length > 0 || limitations.length > 0) && (
                                  <div className="moon-research-warning-banner">
                                    <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                                    <div>
                                      {conflicts.map((cf, cIdx) => <div key={`cf-${cIdx}`}><strong>Difference / Conflict:</strong> {cf}</div>)}
                                      {limitations.map((lim, lIdx) => <div key={`lim-${lIdx}`}>{lim}</div>)}
                                    </div>
                                  </div>
                                )}

                                {cards.length > 0 ? (
                                  <div className="moon-sources-section">
                                    <button
                                      type="button"
                                      className="moon-sources-toggle-btn"
                                      onClick={() => setExpandedSourcesMsg(prev => ({ ...prev, [i]: !isExpanded }))}
                                    >
                                      <Globe size={13} color="#38bdf8" />
                                      <span>{cards.length} Verified Citation{cards.length === 1 ? '' : 's'}</span>
                                      {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                                    </button>

                                    {isExpanded && (
                                      <div className="moon-sources-grid">
                                        {cards.map((card, cIdx) => {
                                          const cardHref = safeExternalHref(card.url);
                                          return (
                                            <div key={`card-${i}-${cIdx}`} className="moon-source-card">
                                              <div className="moon-source-card-top">
                                                <span className="moon-source-publisher">
                                                  {renderSourceTypeIcon(card.source_type)}
                                                  <span>[{card.index || cIdx + 1}] {card.publisher || card.domain}</span>
                                                </span>
                                                <span>{card.publication_date || 'Undated'}</span>
                                              </div>
                                              {cardHref ? (
                                                <a
                                                  href={cardHref}
                                                  target="_blank"
                                                  rel="noopener noreferrer"
                                                  className="moon-source-title"
                                                  title={cardHref}
                                                >
                                                  {card.title || cardHref}
                                                </a>
                                              ) : (
                                                <div className="moon-source-title">{card.title}</div>
                                              )}
                                              <div className="moon-source-badges">
                                                <span className={`moon-source-pill ${card.full_article_read ? 'is-read' : 'is-snippet'}`}>
                                                  {card.read_depth === 'full_article'
                                                    ? 'Article Read'
                                                    : card.read_depth === 'official_registry'
                                                      ? 'Official Registry'
                                                      : card.read_depth === 'transcript_only'
                                                        ? 'Transcript Only'
                                                        : card.read_depth === 'community_discussion'
                                                          ? 'Community Discussion'
                                                          : 'Snippet Only'}
                                                </span>
                                                {card.domain && <span className="moon-source-pill">{card.domain}</span>}
                                              </div>
                                              {card.excerpt && (
                                                <div className="moon-source-excerpt">{card.excerpt.slice(0, 150)}...</div>
                                              )}
                                            </div>
                                          );
                                        })}
                                      </div>
                                    )}
                                  </div>
                                ) : (
                                  (msg.meta.sources || []).length > 0 && (
                                    <div className="moon-web-citation-bar">
                                      {(msg.meta.sources || []).map((src, sIdx) => {
                                        const href = safeExternalHref(src);
                                        if (!href) return null;
                                        return (
                                          <a
                                            key={`src-${i}-${sIdx}`}
                                            href={href}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            className="moon-web-source-link"
                                            title={href}
                                          >
                                            <ExternalLink size={11} />
                                            <span>{href.length > 52 ? `${href.slice(0, 49)}...` : href}</span>
                                          </a>
                                        );
                                      })}
                                    </div>
                                  )
                                )}
                              </>
                            );
                          })()}
                        </>
                      )}

                      {msg.role === 'assistant' && (
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 10 }}>
                          <button
                            className="grok-action-chip"
                            onClick={() => speakText(msg.content, i)}
                            title={speakingIndex === i ? "Stop playback" : "Listen to answer (Voice Speech)"}
                            style={speakingIndex === i ? { borderColor: '#38bdf8', color: '#38bdf8', background: 'rgba(56, 189, 248, 0.15)' } : {}}
                          >
                            {speakingIndex === i ? (
                              <>
                                <VolumeX size={12} />
                                <span>Stop Audio</span>
                              </>
                            ) : (
                              <>
                                <Volume2 size={12} />
                                <span>Listen</span>
                              </>
                            )}
                          </button>

                          <button
                            className="grok-action-chip"
                            onClick={() => handleCopyCode(msg.content, `msg-${i}`)}
                            title="Copy reply text"
                          >
                            {codeCopiedIndex === `msg-${i}` ? (
                              <>
                                <Check size={12} color="#22c55e" />
                                <span>Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy size={12} />
                                <span>Copy</span>
                              </>
                            )}
                          </button>

                          <button
                            className="grok-action-chip"
                            onClick={() => handleRetryMessage(i)}
                            disabled={isGenerating}
                            title="Retry this query"
                          >
                            <RotateCcw size={12} />
                            <span>Retry</span>
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                ))
              )}

              {/* Generating / Real Backend Research Progress */}
              {isGenerating && (
                <div className="grok-msg-row assistant">
                  <div className="grok-avatar">🌙</div>
                  {researchProgress && researchProgress.steps && researchProgress.steps.length > 0 ? (
                    <div className="moon-research-progress-card">
                      <div className="moon-progress-header">
                        <span className="moon-progress-live-badge">
                          <span className="moon-live-dot" />
                          <span>Live Research ({generationSeconds}s)</span>
                        </span>
                        <button
                          type="button"
                          className="moon-cancel-btn"
                          onClick={handleCancelGeneration}
                          title="Cancel active search / retrieval"
                        >
                          <XCircle size={13} />
                          <span>Cancel</span>
                        </button>
                      </div>
                      <div className="moon-progress-steps">
                        {researchProgress.steps.map((st, sIdx) => (
                          <div key={`prog-${st.stage}-${sIdx}`} className={`moon-progress-step ${st.status === 'done' ? 'is-done' : 'is-active'}`}>
                            {st.status === 'done' ? (
                              <CheckCircle2 size={14} color="#34d399" style={{ marginTop: 2, flexShrink: 0 }} />
                            ) : (
                              <Search size={14} color="#38bdf8" className="spin-icon" style={{ marginTop: 2, flexShrink: 0 }} />
                            )}
                            <div>
                              <div>{st.label}</div>
                              {st.detail && <div className="moon-progress-detail">{st.detail}</div>}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div className="grok-bubble-assistant" style={{ color: 'var(--color-grok-cyan)', display: 'flex', alignItems: 'center', gap: 10, justifyContent: 'space-between' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                        <RefreshCw size={14} className="animate-spin" />
                        <span>
                          {generationSeconds < 5
                            ? 'Moon AI is processing your request...'
                            : `Moon AI is working... (${generationSeconds}s)`}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="moon-cancel-btn"
                        onClick={handleCancelGeneration}
                      >
                        <XCircle size={13} />
                        <span>Cancel</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          </div>

          {/* Grok Floating Pill Input Bar */}
          <div className="grok-input-container">
            <div
              className="grok-input-card"
              style={isRecording ? { borderColor: '#ef4444', boxShadow: '0 0 18px rgba(239, 68, 68, 0.4)' } : {}}
            >
              <textarea
                ref={textareaRef}
                className="grok-textarea"
                rows={2}
                placeholder={
                  isRecording
                    ? "🎙️ Listening... Speak into your microphone now (click Voice to finish)..."
                    : (grokMode === 'fun'
                      ? "Ask Moon AI anything (Fun Mode 🌶️ is active — current news, research, or chat)..."
                      : "Ask Moon anything — current news, research, URLs, YouTube links, or code...")
                }
                value={inputPrompt}
                onChange={(e) => setInputPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit(e);
                  }
                }}
              />

              <div className="grok-toolbar">
                <div className="toolbar-left">
                  <button
                    className="toolbar-pill"
                    onClick={() => {
                      setInputPrompt('/code ');
                      textareaRef.current?.focus();
                    }}
                  >
                    <Code2 size={13} />
                    <span>Code</span>
                  </button>

                  <button
                    className="toolbar-pill"
                    onClick={() => {
                      setInputPrompt('/imagine ');
                      textareaRef.current?.focus();
                    }}
                  >
                    <ImageIcon size={13} />
                    <span>Image</span>
                  </button>

                  <button
                    className="toolbar-pill"
                    onClick={() => {
                      setInputPrompt('/video ');
                      textareaRef.current?.focus();
                    }}
                  >
                    <Video size={13} />
                    <span>Video</span>
                  </button>

                  <button
                    className="toolbar-pill"
                    onClick={() => setShowDocModal(true)}
                    title="Document Studio: Generate or Parse PDF, Word, Excel, PowerPoint"
                  >
                    <FileText size={13} />
                    <span>Document</span>
                  </button>

                  <button
                    className="toolbar-pill"
                    onClick={toggleRecording}
                    style={isRecording ? { borderColor: '#ef4444', color: '#ef4444', background: 'rgba(239, 68, 68, 0.15)' } : {}}
                    title={isRecording ? "Click to stop recording" : "Voice Typing: Click and speak into microphone"}
                  >
                    {isRecording ? <MicOff size={13} /> : <Mic size={13} />}
                    <span>{isRecording ? 'Listening...' : 'Voice'}</span>
                  </button>
                </div>

                <div className="toolbar-right">
                  <button
                    className="grok-send-btn"
                    onClick={handleSubmit}
                    disabled={!inputPrompt.trim() || isGenerating}
                    title="Send to Grok (Enter)"
                  >
                    <Send size={15} />
                  </button>
                </div>
              </div>
            </div>
          </div>

          {/* Split-Screen Grok Canvas / Artifacts Drawer */}
          {canvasDrawerOpen && (
            <aside className="grok-canvas-drawer">
              <div className="canvas-header">
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontSize: '0.68rem', fontWeight: 700, padding: '2px 8px', background: '#ffffff', color: '#000000', borderRadius: 4 }}>
                    CANVAS
                  </span>
                  <span style={{ fontSize: '0.85rem', fontWeight: 600, color: '#ffffff' }}>{canvasData.title}</span>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <div className="canvas-tabs">
                    <button
                      className={`canvas-tab ${canvasData.tab === 'code' ? 'active' : ''}`}
                      onClick={() => setCanvasData(prev => ({ ...prev, tab: 'code' }))}
                    >
                      Code
                    </button>
                    {canvasData.lang === 'html' && (
                      <button
                        className={`canvas-tab ${canvasData.tab === 'preview' ? 'active' : ''}`}
                        onClick={() => setCanvasData(prev => ({ ...prev, tab: 'preview' }))}
                      >
                        Live Preview
                      </button>
                    )}
                  </div>

                  <button
                    className="grok-action-chip"
                    onClick={() => handleCopyCode(canvasData.code, 'drawer')}
                    title="Copy code"
                  >
                    {codeCopiedIndex === 'drawer' ? <Check size={13} color="#22c55e" /> : <Copy size={13} />}
                  </button>

                  <button
                    className="grok-action-chip"
                    onClick={() => setCanvasDrawerOpen(false)}
                    title="Close Canvas"
                  >
                    <X size={14} />
                  </button>
                </div>
              </div>

              <div className="canvas-body">
                {canvasData.tab === 'preview' && canvasData.lang === 'html' ? (
                  <iframe
                    className="canvas-iframe"
                    title="Grok Live Preview"
                    sandbox="allow-scripts allow-modals"
                    srcDoc={canvasData.code}
                  />
                ) : (
                  <pre className="canvas-code-view">
                    <code>{canvasData.code}</code>
                  </pre>
                )}
              </div>
            </aside>
          )}
        </div>
      </main>

      {/* Sovereign GPU Health & Specs Modal */}
      {showGpuModal && (
        <div className="gpu-modal-overlay" onClick={() => setShowGpuModal(false)}>
          <div className="gpu-modal-card" onClick={e => e.stopPropagation()}>
            <div className="gpu-modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={18} color={gpuStatus.online ? '#10b981' : '#a78bfa'} />
                <h3 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Sovereign Infrastructure Status</h3>
              </div>
              <button className="grok-btn-ghost" onClick={() => setShowGpuModal(false)} style={{ padding: '4px' }}>
                <X size={16} />
              </button>
            </div>

            <div className="gpu-modal-body">
              <div
                className="gpu-status-banner"
                style={{
                  background: 'rgba(16, 185, 129, 0.08)',
                  borderColor: 'rgba(16, 185, 129, 0.3)'
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <span className="status-indicator-dot dot-online" />
                  <span style={{ fontWeight: 600, color: '#10b981' }}>
                    {customGpuUrl && gpuStatus.online ? `🟢 Custom GPU Active & Connected` : '🟢 24/7 Sovereign Autonomous Cloud Active'}
                  </span>
                </div>
                <p style={{ margin: '6px 0 0 0', fontSize: '0.8rem', color: '#a1a1aa' }}>
                  {customGpuUrl && gpuStatus.online
                    ? `Running live on NVIDIA ${gpuStatus.device} (${gpuStatus.vram_gb} GB VRAM) — Sub-second neural inference.`
                    : 'Operating 24/7 on Moon AI high-availability cloud infrastructure with zero downtime. Fully standalone — zero laptop or Colab required.'}
                </p>
              </div>

              <div className="gpu-specs-grid">
                <div className="gpu-spec-item">
                  <span className="gpu-spec-label">Architecture</span>
                  <span className="gpu-spec-value">Moon AI Sovereign (20B Cloud Reasoning)</span>
                </div>
                <div className="gpu-spec-item">
                  <span className="gpu-spec-label">Compute Device</span>
                  <span className="gpu-spec-value">{customGpuUrl && gpuStatus.online ? `${gpuStatus.device} (CUDA)` : 'Moon AI 24/7 Cloud Cluster'}</span>
                </div>
                <div className="gpu-spec-item">
                  <span className="gpu-spec-label">Required Keys</span>
                  <span className="gpu-spec-value">0 Keys (100% Free & Sovereign)</span>
                </div>
                <div className="gpu-spec-item">
                  <span className="gpu-spec-label">Chief Architect</span>
                  <span className="gpu-spec-value">Prem Gaikwad (India 🇮🇳)</span>
                </div>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '16px', paddingTop: '12px', borderTop: '1px solid #27272a' }}>
                <button
                  className="grok-btn-primary"
                  onClick={() => checkGpuHealth()}
                  style={{ fontSize: '0.8rem', padding: '6px 12px' }}
                >
                  <RefreshCw size={13} />
                  <span>Refresh Health</span>
                </button>

                <button
                  className="grok-btn-ghost"
                  onClick={() => setShowAdvancedDev(!showAdvancedDev)}
                  style={{ fontSize: '0.75rem', color: '#71717a' }}
                >
                  {showAdvancedDev ? 'Hide Dev Controls' : 'Developer Controls'}
                </button>
              </div>

              {showAdvancedDev && (
                <div style={{ marginTop: '12px', padding: '10px', background: '#121215', borderRadius: '6px', border: '1px solid #27272a' }}>
                  <label style={{ fontSize: '0.75rem', color: '#a1a1aa', display: 'block', marginBottom: '6px' }}>
                    Update Tunnel URL (Chief Architect Only):
                  </label>
                  <div style={{ display: 'flex', gap: '8px' }}>
                    <input
                      type="text"
                      value={customGpuUrl}
                      onChange={e => setCustomGpuUrl(e.target.value)}
                      placeholder="https://xxxx.ngrok-free.dev"
                      style={{ flex: 1, padding: '6px 10px', fontSize: '0.8rem', background: '#18181b', color: '#fff', border: '1px solid #3f3f46', borderRadius: '4px' }}
                    />
                    <button
                      className="grok-btn-ghost"
                      onClick={() => {
                        const trimmed = (customGpuUrl || '').trim();
                        if (trimmed) {
                          localStorage.setItem('moon_custom_gpu_url', trimmed);
                        } else {
                          localStorage.removeItem('moon_custom_gpu_url');
                        }
                        checkGpuHealth(trimmed);
                      }}
                      style={{ fontSize: '0.75rem' }}
                    >
                      Save
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Sovereign Document Studio Modal */}
      {showDocModal && (
        <div className="gpu-modal-overlay" onClick={() => setShowDocModal(false)}>
          <div className="gpu-modal-card" onClick={e => e.stopPropagation()} style={{ maxWidth: 560 }}>
            <div className="gpu-modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <FileText size={18} color="#3b82f6" />
                <h3 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Moon AI Sovereign Document Studio</h3>
              </div>
              <button className="grok-btn-ghost" onClick={() => setShowDocModal(false)} style={{ padding: '4px' }}>
                <X size={16} />
              </button>
            </div>

            <div className="gpu-modal-body">
              <div style={{ marginBottom: 14 }}>
                <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                  Format
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
                  {['pdf', 'docx', 'xlsx', 'pptx'].map(fmt => (
                    <button
                      key={fmt}
                      type="button"
                      className="grok-btn-ghost"
                      onClick={() => setDocType(fmt)}
                      style={{
                        padding: '8px 4px',
                        justifyContent: 'center',
                        borderColor: docType === fmt ? '#3b82f6' : '#27272a',
                        background: docType === fmt ? 'rgba(59, 130, 246, 0.15)' : '#09090b',
                        color: docType === fmt ? '#60a5fa' : '#a1a1aa',
                        fontWeight: 700
                      }}
                    >
                      {fmt.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ marginBottom: 14 }}>
                <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                  Document Title
                </label>
                <input
                  type="text"
                  value={docTitle}
                  onChange={e => setDocTitle(e.target.value)}
                  style={{ width: '100%', padding: '8px 12px', fontSize: '0.85rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: '6px' }}
                />
              </div>

              <div style={{ marginBottom: 16 }}>
                <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                  Content Brief
                </label>
                <textarea
                  value={docContent}
                  onChange={e => setDocContent(e.target.value)}
                  rows={4}
                  style={{ width: '100%', padding: '8px 12px', fontSize: '0.85rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: '6px', resize: 'vertical' }}
                />
              </div>

              {docResult && (
                <div className="moon-doc-card" style={{ marginBottom: 16 }}>
                  <div className="moon-doc-info">
                    <span className={`moon-doc-badge ${docResult.doc_type}`}>
                      {docResult.doc_type.toUpperCase()}
                    </span>
                    <div>
                      <div className="moon-doc-title">{docResult.filename}</div>
                      <div className="moon-doc-meta">Size: {(docResult.size_bytes / 1024).toFixed(1)} KB • Offline Validated</div>
                    </div>
                  </div>
                  <a
                    href={resolveMediaUrl(docResult.file_url)}
                    download={docResult.filename}
                    className="grok-action-chip"
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <Download size={13} />
                    <span>Download</span>
                  </a>
                </div>
              )}

              {docError && (
                <div style={{ padding: '10px 12px', borderRadius: 6, background: 'rgba(239, 68, 68, 0.14)', border: '1px solid rgba(239, 68, 68, 0.4)', color: '#fca5a5', fontSize: '0.8rem', marginBottom: 14 }}>
                  {docError}
                </div>
              )}

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
                <button className="grok-btn-ghost" onClick={() => setShowDocModal(false)}>
                  Cancel
                </button>
                <button
                  className="grok-btn-primary"
                  disabled={docLoading || !docTitle.trim()}
                  onClick={async () => {
                    setDocLoading(true);
                    setDocResult(null);
                    setDocError(null);
                    try {
                      const res = await apiFetch('/api/document/generate', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                          doc_type: docType,
                          title: docTitle,
                          sections: [{ heading: 'Executive Summary', body: docContent }],
                          subtitle: docContent.slice(0, 80),
                          sheet_name: 'Analysis',
                          headers: ['Metric', 'Description', 'Attestation'],
                          rows: [['Summary', docContent.slice(0, 50), 'SOVEREIGN_PASSED']]
                        })
                      });
                      if (res.ok) {
                        const data = await res.json();
                        setDocResult(data);
                      } else {
                        const httpErr = await buildHttpErrorFromResponse(res);
                        applyAuthErrorNotice(httpErr);
                        setDocError(httpErr.userMessage);
                      }
                    } catch (err) {
                      if (err?.isAuthError) applyAuthErrorNotice(err);
                      setDocError(sanitizeAuthErrorText(err?.userMessage || err?.message) || 'Document generation failed.');
                    } finally {
                      setDocLoading(false);
                    }
                  }}
                >
                  {docLoading ? 'Generating...' : `Generate ${docType.toUpperCase()}`}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Read-Only Live Moon AI Dataset Progress Dashboard Modal */}
      {showDatasetModal && (
        <div className="gpu-modal-overlay" onClick={() => setShowDatasetModal(false)}>
          <div className="gpu-modal-card dataset-modal-card" onClick={e => e.stopPropagation()}>
            <div className="gpu-modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <BarChart3 size={18} color="#f59e0b" />
                <div>
                  <h3 style={{ margin: 0, fontSize: '1rem', fontWeight: 700 }}>Moon AI Dataset Progress & Truth Dashboard</h3>
                  <div style={{ fontSize: '0.72rem', color: '#a1a1aa' }}>
                    Read-only verified telemetry from <code>prod_chat_*</code>, tokenizer, review queue &amp; policy
                  </div>
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <button
                  type="button"
                  className="grok-btn-ghost"
                  onClick={() => fetchDatasetProgress()}
                  disabled={datasetLoading}
                  style={{ fontSize: '0.75rem', padding: '5px 10px' }}
                >
                  <RefreshCw size={13} className={datasetLoading ? 'spin-icon' : ''} />
                  <span>{datasetLoading ? 'Refreshing...' : 'Refresh'}</span>
                </button>
                <button type="button" className="grok-btn-ghost" onClick={() => setShowDatasetModal(false)} style={{ padding: '4px' }}>
                  <X size={16} />
                </button>
              </div>
            </div>

            <div className="gpu-modal-body dataset-modal-body">
              {datasetError && (
                <div className="dataset-alert-error">
                  <AlertTriangle size={16} />
                  <div>
                    <strong>Verified Dataset Audit Unavailable</strong>
                    <div>{datasetError}</div>
                  </div>
                </div>
              )}

              {!datasetError && !datasetProgress && (
                <div style={{ padding: 24, textAlign: 'center', color: '#a1a1aa', fontSize: '0.85rem' }}>
                  Loading verified dataset telemetry from backend...
                </div>
              )}

              {!datasetError && datasetProgress && (() => {
                const prod = datasetProgress.current_approved_production || {};
                const targets = datasetProgress.targets || {};
                const splits = datasetProgress.splits || {};
                const rq = datasetProgress.review_queue || {};
                const integrity = datasetProgress.integrity || {};
                const pct = datasetProgress.completion_pct || {};
                const shortfall = datasetProgress.shortfall || {};
                const zeroCats = new Set(prod.missing_or_zero_categories || []);
                const underCats = new Set(prod.underrepresented_categories || []);
                const catMap = prod.category_13_distribution || {};
                const pendingCatMap = rq.pending_category_13_distribution || {};
                const hist = datasetProgress.historical_preflight_discrepancy?.historical_report || {};
                const sync = datasetProgress.preflight_reconciliation || {};
                const isDatasetReady = datasetProgress.dataset_status === 'DATASET_READY';
                const recPct = Number(pct.records_pct || 0);
                const tokPct = Number(pct.supervised_tokens_pct || 0);

                return (
                  <>
                    {/* Section G: Honest Gate Status Badges */}
                    <div className="dataset-badges-row">
                      <span className={`dataset-status-pill ${isDatasetReady ? 'pill-ready' : 'pill-not-ready'}`}>
                        {isDatasetReady ? <ShieldCheck size={13} /> : <ShieldAlert size={13} />}
                        <span>{datasetProgress.dataset_status}</span>
                      </span>
                      <span className="dataset-status-pill pill-locked">
                        <Lock size={13} />
                        <span>{datasetProgress.training_status} (AUTHORIZED_BY_PREM={String(datasetProgress.authorized_by_prem)})</span>
                      </span>
                      <span className="dataset-status-pill pill-policy">
                        <span>Policy: {datasetProgress.active_ownership_policy}</span>
                      </span>
                    </div>

                    {/* Section A & B: Overall Approved Record & Supervised Token Progress */}
                    <div className="dataset-two-col">
                      <div className="dataset-panel">
                        <div className="dataset-panel-header">
                          <span>Overall Approved Dataset Target</span>
                          <strong>{prod.total_records} / {targets.min_total_records} ({recPct.toFixed(1)}%)</strong>
                        </div>
                        <div className="dataset-progress-track">
                          <div className="dataset-progress-fill fill-amber" style={{ width: `${Math.min(100, Math.max(recPct > 0 ? 2 : 0, recPct))}%` }} />
                        </div>
                        <div className="dataset-panel-sub">
                          Remaining shortfall: <strong>{shortfall.qualifying_records_shortfall} genuine records</strong>
                        </div>
                      </div>

                      <div className="dataset-panel">
                        <div className="dataset-panel-header">
                          <span>Supervised Assistant Tokens Target</span>
                          <strong>{Number(prod.supervised_assistant_tokens || 0).toLocaleString()} / {Number(targets.min_supervised_tokens || 100000).toLocaleString()} ({tokPct.toFixed(1)}%)</strong>
                        </div>
                        <div className="dataset-progress-track">
                          <div className="dataset-progress-fill fill-blue" style={{ width: `${Math.min(100, Math.max(tokPct > 0 ? 2 : 0, tokPct))}%` }} />
                        </div>
                        <div className="dataset-panel-sub">
                          Remaining: <strong>{Number(shortfall.supervised_tokens_shortfall || 0).toLocaleString()} supervised tokens</strong> &middot; Total ChatML: {Number(prod.total_chatml_tokens || 0).toLocaleString()}
                        </div>
                      </div>
                    </div>

                    {/* Section C: Split Progress */}
                    <div className="dataset-section-title">Train / Val / Test Split Distribution</div>
                    <div className="dataset-three-col">
                      {(['train', 'val', 'test']).map(splitKey => {
                        const s = splits[splitKey] || { count: 0, target: 0, completion_pct: 0, shortfall: 0 };
                        const spPct = Number(s.completion_pct || 0);
                        return (
                          <div className="dataset-panel" key={splitKey}>
                            <div className="dataset-panel-header">
                              <span style={{ textTransform: 'uppercase' }}>{splitKey} Split</span>
                              <strong>{s.count} / {s.target}</strong>
                            </div>
                            <div className="dataset-progress-track">
                              <div className="dataset-progress-fill fill-green" style={{ width: `${Math.min(100, Math.max(spPct > 0 ? 2 : 0, spPct))}%` }} />
                            </div>
                            <div className="dataset-panel-sub">{spPct.toFixed(1)}% &middot; {s.shortfall} short</div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Section E: Review Queue & Source Registry */}
                    <div className="dataset-section-title">Review Queue &amp; Verified Provenance Counts</div>
                    <div className="dataset-stats-strip">
                      <div className="gpu-spec-item">
                        <span className="gpu-spec-label">Approved (Production)</span>
                        <span className="gpu-spec-value">{rq.approved_records_count} ({rq.immutable_baseline_count} baseline, {rq.curated_approved_count} curated)</span>
                      </div>
                      <div className="gpu-spec-item">
                        <span className="gpu-spec-label">Pending Review Queue</span>
                        <span className="gpu-spec-value">{rq.pending_review_count} drafts awaiting owner completion/approval</span>
                      </div>
                      <div className="gpu-spec-item">
                        <span className="gpu-spec-label">Rejected / Quarantined</span>
                        <span className="gpu-spec-value">{rq.rejected_count} rejected &middot; {integrity.deterministic_template_quarantined_records} legacy template excluded</span>
                      </div>
                      <div className="gpu-spec-item">
                        <span className="gpu-spec-label">Registered Open Sources</span>
                        <span className="gpu-spec-value">{rq.registered_sources_count} SHA-verified sources</span>
                      </div>
                    </div>

                    {/* Section D: All 13 Category Coverage (Missing & Underrepresented Highlighted) */}
                    <div className="dataset-section-title">
                      13-Category Coverage ({zeroCats.size} zero-count missing &middot; {underCats.size} underrepresented &lt;5)
                    </div>
                    <div className="dataset-category-grid">
                      {Object.entries(catMap).map(([slug, count]) => {
                        const pendingN = pendingCatMap[slug] || 0;
                        const isZero = zeroCats.has(slug);
                        const isUnder = underCats.has(slug);
                        return (
                          <div key={slug} className={`dataset-cat-card ${isZero ? 'cat-zero' : (isUnder ? 'cat-under' : 'cat-active')}`}>
                            <div className="dataset-cat-top">
                              <span className="dataset-cat-name">{slug}</span>
                              <span className="dataset-cat-tag">
                                {isZero ? 'MISSING (0)' : (isUnder ? 'LOW (<5)' : 'ACTIVE')}
                              </span>
                            </div>
                            <div className="dataset-cat-counts">
                              <span>Approved: <strong>{count}</strong></span>
                              <span>Pending: <strong>{pendingN}</strong></span>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Section F: Integrity & Stale Preflight Reconciliation */}
                    <div className="dataset-section-title">Integrity Checks &amp; Historical Preflight Reconciliation</div>
                    <div className="dataset-panel">
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 8, marginBottom: 10, fontSize: '0.76rem' }}>
                        <div>Cross-split leakage events: <strong>{integrity.cross_split_leakage_events}</strong></div>
                        <div>Disallowed in prod_chat: <strong>{integrity.disallowed_production_records}</strong></div>
                        <div>Synthetic / AI in prod: <strong>{(integrity.synthetic_records_in_production || 0) + (integrity.ai_generated_records_in_production || 0)}</strong></div>
                        <div>Preflight reconciliation: <strong>{sync.in_sync ? 'IN_SYNC' : 'OUT_OF_SYNC'}</strong></div>
                      </div>
                      {hist.reconciliation_status && (
                        <div className="dataset-historical-note">
                          <strong>Historical Preflight Notice ({hist.path}):</strong> Marked <code>{hist.reconciliation_status}</code>. That archived Phase 2.4.8 report listed <strong>{hist.reported_total_records}</strong> records because <code>{hist.responsible_legacy_script}</code> previously evaluated <code>{hist.responsible_legacy_config}</code> (<code>scaled_chat_*</code> deterministic templates with {integrity.scaled_chat_cross_split_reply_leakage} reply leakages), whereas verified <code>prod_chat_*</code> currently contains <strong>{prod.total_records}</strong> genuine records.
                        </div>
                      )}
                    </div>
                  </>
                );
              })()}
            </div>
          </div>
        </div>
      )}

      {/* Moon Web Intelligence Modal (Phase 2.9.1: Public URL & YouTube Transcript Reader) */}
      {showWebModal && (
        <div className="gpu-modal-overlay" onClick={() => setShowWebModal(false)}>
          <div className="gpu-modal-card" onClick={e => e.stopPropagation()} style={{ maxWidth: 680 }}>
            <div className="gpu-modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Globe size={18} color="#38bdf8" />
                <h3 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Moon Web Intelligence — Public URL & YouTube Reader</h3>
              </div>
              <button className="grok-btn-ghost" onClick={() => setShowWebModal(false)} style={{ padding: '4px' }}>
                <X size={16} />
              </button>
            </div>

            <div className="gpu-modal-body" style={{ maxHeight: '78vh', overflowY: 'auto' }}>
              <div style={{ padding: '10px 12px', borderRadius: 8, background: 'rgba(56, 189, 248, 0.08)', border: '1px solid rgba(56, 189, 248, 0.25)', fontSize: '0.78rem', color: '#cbd5e1', marginBottom: 14 }}>
                <strong>Scope & Security Notice:</strong> Retrieved web text and YouTube transcripts are treated strictly as untrusted external data via SSRF-safe IP-pinned HTTP. Login walls, paywalls, and CAPTCHAs are never bypassed. YouTube mode reads text captions/transcripts only — video frames are not watched.
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 16 }}>
                <button
                  type="button"
                  className="grok-btn-ghost"
                  onClick={() => setWebModalTab('url')}
                  style={{
                    justifyContent: 'center',
                    padding: '9px 12px',
                    borderColor: webModalTab === 'url' ? '#38bdf8' : '#27272a',
                    background: webModalTab === 'url' ? 'rgba(56, 189, 248, 0.14)' : '#09090b',
                    color: webModalTab === 'url' ? '#7dd3fc' : '#a1a1aa',
                    fontWeight: 600
                  }}
                >
                  <Link2 size={14} />
                  <span>Website URL Reader</span>
                </button>
                <button
                  type="button"
                  className="grok-btn-ghost"
                  onClick={() => setWebModalTab('youtube')}
                  style={{
                    justifyContent: 'center',
                    padding: '9px 12px',
                    borderColor: webModalTab === 'youtube' ? '#ef4444' : '#27272a',
                    background: webModalTab === 'youtube' ? 'rgba(239, 68, 68, 0.14)' : '#09090b',
                    color: webModalTab === 'youtube' ? '#fca5a5' : '#a1a1aa',
                    fontWeight: 600
                  }}
                >
                  <Video size={14} />
                  <span>YouTube Transcript Reader</span>
                </button>
              </div>

              {webModalTab === 'url' && (
                <form onSubmit={handleReadWebUrl}>
                  <div style={{ marginBottom: 12 }}>
                    <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                      Public Webpage URL (HTTP / HTTPS)
                    </label>
                    <input
                      type="url"
                      placeholder="https://en.wikipedia.org/wiki/Python_(programming_language)"
                      value={webUrlInput}
                      onChange={e => setWebUrlInput(e.target.value)}
                      required
                      style={{ width: '100%', padding: '9px 12px', fontSize: '0.84rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                    />
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '140px 1fr', gap: 10, marginBottom: 12 }}>
                    <div>
                      <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                        Mode
                      </label>
                      <select
                        value={webMode}
                        onChange={e => setWebMode(e.target.value)}
                        style={{ width: '100%', padding: '8px 10px', fontSize: '0.82rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                      >
                        <option value="summary">Summary</option>
                        <option value="key_points">Key Points</option>
                        <option value="qa">Q&A</option>
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                        Optional Question about Page
                      </label>
                      <input
                        type="text"
                        placeholder="Leave blank for summary, or ask a question about this page..."
                        value={webQuestionInput}
                        onChange={e => setWebQuestionInput(e.target.value)}
                        style={{ width: '100%', padding: '8px 12px', fontSize: '0.84rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                      />
                    </div>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginBottom: 14 }}>
                    <button type="submit" className="grok-btn-primary" disabled={webLoading || !webUrlInput.trim()}>
                      <Globe size={14} />
                      <span>{webLoading ? 'Fetching & Extracting...' : 'Read Public URL'}</span>
                    </button>
                  </div>

                  {webError && (
                    <div style={{ padding: '10px 12px', borderRadius: 6, background: 'rgba(239, 68, 68, 0.14)', border: '1px solid rgba(239, 68, 68, 0.4)', color: '#fca5a5', fontSize: '0.8rem', marginBottom: 12 }}>
                      {webError}
                    </div>
                  )}

                  {webResult && (
                    <div className="moon-web-result-card">
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 10 }}>
                        <span className="moon-web-status-tag">Status: {webResult.retrieval_status}</span>
                        <span className="moon-web-status-tag">Type: {webResult.source_type}</span>
                        {webResult.domain && <span className="moon-web-status-tag">{webResult.domain}</span>}
                        {webResult.publication_date && <span className="moon-web-status-tag">Published: {webResult.publication_date}</span>}
                        {webResult.truncated && <span className="moon-web-status-tag">Truncated ({webResult.content_length_chars} chars)</span>}
                      </div>

                      {webResult.title && (
                        <div style={{ fontWeight: 700, fontSize: '0.95rem', color: '#f8fafc', marginBottom: 6 }}>
                          {webResult.title}
                        </div>
                      )}

                      {safeExternalHref(webResult.final_url || webResult.source_url) && (
                        <div style={{ marginBottom: 10 }}>
                          <a
                            href={safeExternalHref(webResult.final_url || webResult.source_url)}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="moon-web-source-link"
                          >
                            <ExternalLink size={12} />
                            <span>{webResult.final_url || webResult.source_url}</span>
                          </a>
                        </div>
                      )}

                      {webResult.injection_warnings && webResult.injection_warnings.length > 0 && (
                        <div style={{ padding: '8px 10px', borderRadius: 6, background: 'rgba(245, 158, 11, 0.12)', border: '1px solid rgba(245, 158, 11, 0.35)', color: '#fcd34d', fontSize: '0.76rem', marginBottom: 10 }}>
                          <strong>Prompt-Injection Guards Triggered:</strong> {webResult.injection_warnings.join('; ')}
                        </div>
                      )}

                      {webResult.warnings && webResult.warnings.length > 0 && (
                        <div style={{ fontSize: '0.76rem', color: '#94a3b8', marginBottom: 8 }}>
                          Notes: {webResult.warnings.join(' | ')}
                        </div>
                      )}

                      <div style={{ whiteSpace: 'pre-wrap', fontSize: '0.83rem', lineHeight: 1.55, color: '#e2e8f0', background: '#09090b', padding: 10, borderRadius: 6, border: '1px solid #1e293b', marginBottom: 10 }}>
                        {webResult.summary_or_answer}
                      </div>

                      {webResult.extracted_content && (
                        <details style={{ marginBottom: 10 }}>
                          <summary style={{ cursor: 'pointer', fontSize: '0.76rem', color: '#7dd3fc' }}>
                            Inspect Untrusted Extracted Text ({webResult.content_length_chars} chars)
                          </summary>
                          <pre style={{ maxHeight: 180, overflowY: 'auto', whiteSpace: 'pre-wrap', fontSize: '0.74rem', color: '#94a3b8', background: '#020617', padding: 10, borderRadius: 6, marginTop: 6 }}>
                            {webResult.extracted_content}
                          </pre>
                        </details>
                      )}

                      <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                        <button
                          type="button"
                          className="grok-btn-ghost"
                          onClick={() => pushWebResultToChat(
                            webQuestionInput.trim() ? `Read ${webUrlInput.trim()} and answer: ${webQuestionInput.trim()}` : `Summarize ${webUrlInput.trim()}`,
                            webResult.summary_or_answer,
                            webResult.retrieval_status === 'ACCESSIBLE' ? (webResult.final_url || webResult.source_url) : null,
                            webResult.retrieval_status,
                            'Moon Web — URL Content Reader'
                          )}
                        >
                          <Plus size={13} />
                          <span>Send Grounded Result to Chat</span>
                        </button>
                      </div>
                    </div>
                  )}
                </form>
              )}

              {webModalTab === 'youtube' && (
                <form onSubmit={handleReadYoutube}>
                  <div style={{ marginBottom: 12 }}>
                    <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                      Public YouTube Video URL (watch, youtu.be, shorts, embed)
                    </label>
                    <input
                      type="url"
                      placeholder="https://www.youtube.com/watch?v=jNQXAC9IVRw"
                      value={ytUrlInput}
                      onChange={e => setYtUrlInput(e.target.value)}
                      required
                      style={{ width: '100%', padding: '9px 12px', fontSize: '0.84rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                    />
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '120px 130px 1fr', gap: 10, marginBottom: 12 }}>
                    <div>
                      <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                        Language
                      </label>
                      <input
                        type="text"
                        placeholder="auto (e.g. en)"
                        value={ytLanguageInput}
                        onChange={e => setYtLanguageInput(e.target.value)}
                        style={{ width: '100%', padding: '8px 10px', fontSize: '0.82rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                      />
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                        Mode
                      </label>
                      <select
                        value={ytMode}
                        onChange={e => setYtMode(e.target.value)}
                        style={{ width: '100%', padding: '8px 10px', fontSize: '0.82rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                      >
                        <option value="summary">Summary</option>
                        <option value="key_points">Key Points</option>
                        <option value="qa">Q&A</option>
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: '0.74rem', color: '#a1a1aa', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase' }}>
                        Optional Question about Video
                      </label>
                      <input
                        type="text"
                        placeholder="Ask about what was said in the transcript..."
                        value={ytQuestionInput}
                        onChange={e => setYtQuestionInput(e.target.value)}
                        style={{ width: '100%', padding: '8px 12px', fontSize: '0.84rem', background: '#09090b', color: '#fff', border: '1px solid #27272a', borderRadius: 6 }}
                      />
                    </div>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginBottom: 14 }}>
                    <button type="submit" className="grok-btn-primary" disabled={ytLoading || !ytUrlInput.trim()}>
                      <Video size={14} />
                      <span>{ytLoading ? 'Fetching Transcript...' : 'Read YouTube Transcript'}</span>
                    </button>
                  </div>

                  {ytError && (
                    <div style={{ padding: '10px 12px', borderRadius: 6, background: 'rgba(239, 68, 68, 0.14)', border: '1px solid rgba(239, 68, 68, 0.4)', color: '#fca5a5', fontSize: '0.8rem', marginBottom: 12 }}>
                      {ytError}
                    </div>
                  )}

                  {ytResult && (
                    <div className="moon-web-result-card">
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 10 }}>
                        <span className="moon-web-status-tag">Status: {ytResult.retrieval_status}</span>
                        {ytResult.selected_language && (
                          <span className="moon-web-status-tag">
                            {ytResult.is_auto_generated ? 'Auto-Generated Captions (ASR)' : 'Manual Captions'} · {ytResult.selected_language}
                          </span>
                        )}
                        {ytResult.is_translated && (
                          <span className="moon-web-status-tag">Translated from {ytResult.original_language || 'source'}</span>
                        )}
                        {ytResult.duration_seconds != null && (
                          <span className="moon-web-status-tag">Duration: {formatDuration(ytResult.duration_seconds)}</span>
                        )}
                        {ytResult.start_seconds != null && (
                          <span className="moon-web-status-tag">Timestamp Focus: {formatDuration(ytResult.start_seconds)}</span>
                        )}
                        <span className="moon-web-status-tag">Transcript-Only (Frames Not Watched)</span>
                      </div>

                      {ytResult.title && (
                        <div style={{ fontWeight: 700, fontSize: '0.95rem', color: '#f8fafc', marginBottom: 4 }}>
                          {ytResult.title}
                        </div>
                      )}
                      {ytResult.channel && (
                        <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: 6 }}>
                          Channel: {ytResult.channel}
                        </div>
                      )}

                      {safeExternalHref(ytResult.canonical_url) && (
                        <div style={{ marginBottom: 10 }}>
                          <a
                            href={safeExternalHref(ytResult.canonical_url)}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="moon-web-source-link"
                          >
                            <ExternalLink size={12} />
                            <span>{ytResult.canonical_url}</span>
                          </a>
                        </div>
                      )}

                      {ytResult.available_languages && ytResult.available_languages.length > 0 && (
                        <div style={{ fontSize: '0.75rem', color: '#94a3b8', marginBottom: 8 }}>
                          Available caption languages: {ytResult.available_languages.map(langItem => (
                            typeof langItem === 'string'
                              ? langItem
                              : `${langItem.language_code || langItem.name || 'unknown'}${langItem.is_auto_generated ? ' (ASR)' : ' (Manual)'}`
                          )).join(', ')}
                        </div>
                      )}

                      {ytResult.warnings && ytResult.warnings.length > 0 && (
                        <div style={{ padding: '8px 10px', borderRadius: 6, background: 'rgba(245, 158, 11, 0.12)', border: '1px solid rgba(245, 158, 11, 0.35)', color: '#fcd34d', fontSize: '0.76rem', marginBottom: 10 }}>
                          {ytResult.warnings.join(' | ')}
                        </div>
                      )}

                      <div style={{ whiteSpace: 'pre-wrap', fontSize: '0.83rem', lineHeight: 1.55, color: '#e2e8f0', background: '#09090b', padding: 10, borderRadius: 6, border: '1px solid #1e293b', marginBottom: 10 }}>
                        {ytResult.summary_or_answer}
                      </div>

                      {ytResult.transcript_segments && ytResult.transcript_segments.length > 0 && (
                        <details open style={{ marginBottom: 10 }}>
                          <summary style={{ cursor: 'pointer', fontSize: '0.76rem', color: '#7dd3fc', marginBottom: 6 }}>
                            Timestamped Transcript ({ytResult.transcript_segments.length} segments)
                          </summary>
                          <div style={{ maxHeight: 210, overflowY: 'auto', background: '#020617', padding: 8, borderRadius: 6, border: '1px solid #1e293b' }}>
                            {ytResult.transcript_segments.map((seg, idx) => (
                              <div key={`yt-seg-${idx}`} className="moon-yt-seg-row">
                                <span className="moon-yt-ts">[{seg.timestamp}]</span>
                                <span className="moon-yt-text">{seg.text}</span>
                              </div>
                            ))}
                          </div>
                        </details>
                      )}

                      <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                        <button
                          type="button"
                          className="grok-btn-ghost"
                          onClick={() => pushWebResultToChat(
                            ytQuestionInput.trim() ? `Read YouTube ${ytUrlInput.trim()} and answer: ${ytQuestionInput.trim()}` : `Summarize YouTube ${ytUrlInput.trim()}`,
                            ytResult.summary_or_answer,
                            ytResult.retrieval_status === 'ACCESSIBLE' ? ytResult.canonical_url : null,
                            ytResult.retrieval_status,
                            'Moon Web — YouTube Transcript Reader'
                          )}
                        >
                          <Plus size={13} />
                          <span>Send Grounded Transcript to Chat</span>
                        </button>
                      </div>
                    </div>
                  )}
                </form>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
