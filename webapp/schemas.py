from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Prompt or input message for the language model"
    )
    mode: Optional[str] = Field(
        default="chat",
        description="Generation persona/mode: 'chat' or 'code'"
    )
    max_new_tokens: int = Field(
        default=180,
        ge=10,
        le=2048,
        description="Maximum number of tokens to generate"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.1,
        le=2.0,
        description="Sampling temperature (lower = more deterministic/precise, higher = more creative)"
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID for conversation memory"
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional user identity checked against verified server-side JWT subject"
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Message cannot be empty or whitespace only.")
        return trimmed

class ChatResponse(BaseModel):
    reply: str
    model_name: str
    prompt_length: int
    tokens_generated: int
    device: str
    session_id: str
    engine_type: str = Field(
        default="sovereign_neural",
        description="Classification of answering engine: 'sovereign_neural', 'deterministic_utility', 'system_reflex', 'system_notice', 'web_retrieval'"
    )
    model_id: str = Field(
        default="moon-chat-pilot-v0",
        description="Identifier of the model or subsystem that produced the answer"
    )
    model_status: str = Field(
        default="MODEL_NOT_READY",
        description="Model status at inference time: 'READY', 'MODEL_NOT_READY', 'CI_TEST_FIXTURE', etc."
    )
    is_neural_generation: bool = Field(
        default=False,
        description="True ONLY if text was synthesized token-by-token by a verified eligible neural model"
    )
    is_deterministic_utility: bool = Field(
        default=False,
        description="True if output was produced by deterministic procedural code, templates, or reflexes"
    )
    is_web_retrieval: bool = Field(
        default=False,
        description="True if output was retrieved from live web search or document citations"
    )
    checkpoint_verified: bool = Field(
        default=False,
        description="True if output was generated from a positively verified genuine strict sovereign checkpoint"
    )
    provenance_status: str = Field(
        default="UNVERIFIED_OR_ABSENT",
        description="Strict sovereign provenance classification of model weights"
    )
    sources: List[str] = Field(
        default_factory=list,
        description="List of verified URL or document citation references (never fabricated)"
    )
    research_sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Rich structured citation metadata cards (title, domain, publication_date, read_depth, url)"
    )
    research_meta: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Structured research telemetry (route, mode, providers_used, limitations, full_web_search_configured)"
    )

class SessionItem(BaseModel):
    id: str
    title: str
    user_id: Optional[str] = "guest"
    created_at: str
    updated_at: str

class CreateSessionRequest(BaseModel):
    title: Optional[str] = "New Chat"
    user_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    model_status: str
    checkpoint_exists: bool
    model_loaded: bool
    device: str
    torch_available: bool
    torch_version: Optional[str] = None
    is_sovereign_ready: bool = Field(
        default=False,
        description="True if a genuine strict sovereign checkpoint is verified and ready for production"
    )
    sovereign_checkpoint_path: Optional[str] = Field(
        default=None,
        description="Path of the verified sovereign checkpoint on disk, if present"
    )

class ModelInfoResponse(BaseModel):
    model_type: str
    checkpoint_path: Optional[str] = None
    model_status: str
    dataset: Optional[str] = None
    vocab_size: Optional[int] = None
    parameters: Optional[int] = None
    block_size: Optional[int] = None
    n_layer: Optional[int] = None
    n_head: Optional[int] = None
    n_embd: Optional[int] = None
    description: str

class ImageGenRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500, description="Image generation prompt")
    style: Optional[str] = Field(default="auto", description="Style preset: auto, cinematic, cyberpunk, photorealistic, anime, quantum")

class ImageGenResponse(BaseModel):
    image_url: str
    filename: str
    prompt: str
    enhanced_prompt: Optional[str] = None
    style: Optional[str] = None
    width: int
    height: int

class VideoGenRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500, description="Video generation prompt")
    duration_sec: float = Field(default=3.0, ge=1.0, le=10.0, description="Video duration in seconds")
    fps: int = Field(default=15, ge=8, le=30, description="Frames per second")

class VideoGenResponse(BaseModel):
    video_url: str
    filename: str
    prompt: str
    mode: str
    duration: float
    fps: int
    total_frames: int
    width: int
    height: int
    render_time_ms: float

class CodeRunRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=5000, description="Python code snippet to execute")

class CodeRunResponse(BaseModel):
    success: bool
    output: str
    error: Optional[str] = None
    exit_code: int
    execution_time_ms: float

class SwitchModelRequest(BaseModel):
    model_name: str = Field(..., description="Target model name: 'llama-3.2', 'gpt2', or 'scratch'")

# --- Self-Learning & Memory Schemas ---
class MemoryItem(BaseModel):
    id: int
    fact: str
    category: str
    created_at: str

class AddMemoryRequest(BaseModel):
    fact: str = Field(..., min_length=2, max_length=500, description="Fact or rule to remember")
    category: Optional[str] = Field(default="general", description="Category for the memory")

class MemoryListResponse(BaseModel):
    memories: List[Dict[str, Any]]
    total: int

class SelfTrainRequest(BaseModel):
    iterations: Optional[int] = Field(default=50, ge=10, le=200)

class SelfTrainResponse(BaseModel):
    success: bool
    message: str
    training_pairs_count: int
    dataset_ready: bool = True

# --- Multimodal & Document Intelligence Schemas ---
class DocumentGenRequest(BaseModel):
    doc_type: str = Field(..., description="Document type: 'pdf', 'docx', 'xlsx', or 'pptx'")
    title: Optional[str] = "Moon AI Sovereign Document"
    author: Optional[str] = "Prem Gaikwad (Moon AI Sovereign Core, India)"
    sections: Optional[List[Dict[str, Any]]] = None
    sheet_name: Optional[str] = "Sheet1"
    headers: Optional[List[str]] = None
    rows: Optional[List[List[Any]]] = None
    subtitle: Optional[str] = None
    slides: Optional[List[Dict[str, Any]]] = None

class DocumentGenResponse(BaseModel):
    status: str
    doc_type: str
    filename: str
    file_path: str
    file_url: str
    size_bytes: int

class DocumentParseRequest(BaseModel):
    filepath: str

class DocumentParseResponse(BaseModel):
    status: str
    filename: str
    extension: str
    size_bytes: int
    text: str
    tables: List[Dict[str, Any]]
    metadata: Dict[str, Any]

class MultimodalDispatchRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Multimodal instruction or generation prompt")
    user_id: Optional[str] = "guest"
    extra_args: Optional[Dict[str, Any]] = None

class MultimodalDispatchResponse(BaseModel):
    modality: str
    engine: str
    reply: str
    artifacts: List[str] = []
    result: Optional[Dict[str, Any]] = None

class SandboxExecuteRequest(BaseModel):
    code: str = Field(..., min_length=1, description="Python code string to execute safely")
    timeout_seconds: Optional[float] = Field(default=7.0, ge=0.5, le=30.0)

class SandboxExecuteResponse(BaseModel):
    success: bool
    output: str
    error: Optional[str] = None
    exit_code: int
    duration_ms: float
    ast_security: str
    artifacts: List[Dict[str, Any]] = []


class DatasetProgressResponse(BaseModel):
    schema_version: str
    generated_at_utc: str
    read_only: bool = True
    dataset_status: str
    training_status: str
    training_locked: bool
    authorized_by_prem: bool
    active_ownership_policy: str
    eligible_for_production_training: bool
    targets: Dict[str, int]
    current_approved_production: Dict[str, Any]
    splits: Dict[str, Any]
    review_queue: Dict[str, Any]
    integrity: Dict[str, Any]
    shortfall: Dict[str, int]
    completion_pct: Dict[str, float]
    historical_preflight_discrepancy: Dict[str, Any]
    preflight_reconciliation: Dict[str, Any]
    manifests: Dict[str, Any]


# --- Phase 2.9.1 Moon Web URL & YouTube Reader Schemas ---
class WebReadRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="Public http/https URL to retrieve and read")
    question: Optional[str] = Field(default=None, max_length=2000, description="Optional question, summary instruction, or analysis prompt")
    mode: str = Field(default="summary", description="Analysis mode: 'summary', 'key_points', 'explain', or 'qa'")
    max_chars: int = Field(default=16000, ge=500, le=16000)


class WebReadResponse(BaseModel):
    source_url: str
    final_url: str
    canonical_url: Optional[str] = None
    domain: str = ""
    source_type: str = "webpage"
    title: str = ""
    publication_date: Optional[str] = None
    author: Optional[str] = None
    site_name: Optional[str] = None
    extracted_content: str = ""
    headings: List[str] = Field(default_factory=list)
    excerpt: str = ""
    content_length_chars: int = 0
    truncated: bool = False
    summary_or_answer: str = ""
    retrieval_status: str
    retrieval_method: str
    http_status_code: Optional[int] = None
    accessed_at_utc: str = ""
    untrusted_content_wrapped: bool = True
    warnings: List[str] = Field(default_factory=list)
    injection_warnings: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class YouTubeReadRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="Public YouTube video URL (watch, youtu.be, shorts, embed)")
    question: Optional[str] = Field(default=None, max_length=2000, description="Optional question or analysis prompt grounded in the transcript")
    mode: str = Field(default="summary", description="Analysis mode: 'summary', 'key_points', 'explain', or 'qa'")
    language: Optional[str] = Field(default=None, max_length=16, description="Preferred ISO caption language code (e.g. 'en', 'hi', 'es')")
    include_transcript: bool = Field(default=True, description="Whether to return full timestamped transcript text and segments")


class YouTubeSegmentItem(BaseModel):
    start_sec: float
    duration_sec: float
    timestamp: str
    text: str


class YouTubeReadResponse(BaseModel):
    source_url: str
    canonical_url: str
    video_id: str = ""
    source_type: str = "youtube_video"
    title: str = ""
    channel: Optional[str] = None
    duration_seconds: Optional[int] = None
    start_seconds: Optional[int] = None
    extracted_transcript: str = ""
    transcript_segments: List[YouTubeSegmentItem] = Field(default_factory=list)
    available_languages: List[Dict[str, Any]] = Field(default_factory=list)
    selected_language: Optional[str] = None
    original_language: Optional[str] = None
    is_auto_generated: Optional[bool] = None
    is_translated: bool = False
    is_incomplete: bool = False
    truncated: bool = False
    summary_or_answer: str = ""
    retrieval_status: str
    retrieval_method: str
    accessed_at_utc: str = ""
    untrusted_content_wrapped: bool = True
    warnings: List[str] = Field(default_factory=list)
    injection_warnings: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RedditReadRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="Public Reddit post or subreddit URL")
    question: Optional[str] = Field(default=None, max_length=2000)


class RedditReadResponse(BaseModel):
    source_url: str
    canonical_url: str
    subreddit: Optional[str] = None
    title: str = ""
    op_author: Optional[str] = None
    score: Optional[int] = None
    selftext: str = ""
    comments: List[Dict[str, Any]] = Field(default_factory=list)
    created_utc: Optional[str] = None
    summary_or_answer: str = ""
    retrieval_status: str
    retrieval_method: str
    accessed_at_utc: str = ""
    source_label: str = "community_discussion"
    warnings: List[str] = Field(default_factory=list)
    injection_warnings: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None


class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    max_results: int = Field(default=8, ge=1, le=15)
    freshness: Optional[str] = Field(default=None, description="'day' | 'week' | 'month' | 'year' | None")
    region_hint: Optional[str] = Field(default=None, max_length=8)
    mode: str = Field(default="general_search")
