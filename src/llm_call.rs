use rung::ladder;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

pub const DEFAULT_MAX_ATTEMPTS: u8 = 3;

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub timeout_secs: u64,
    pub max_tokens: u32,
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: "system".into(), content: content.into() }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".into(), content: content.into() }
    }
}

// ---------------------------------------------------------------------------
// Rung payload
// ---------------------------------------------------------------------------

/// Everything needed for one LLM call attempt.
/// `attempts_remaining` is decremented by the retry edge.
#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub config: LlmConfig,
    pub messages: Vec<ChatMessage>,
    pub attempts_remaining: u8,
}

// ---------------------------------------------------------------------------
// Failure types
// ---------------------------------------------------------------------------

/// Terminal failure — rides the `LlmError` verdict out.
#[derive(Debug, Clone)]
pub enum LlmFailure {
    /// HTTP 401 — bad key, non-retryable.
    Auth(String),
    /// All retry attempts exhausted after transient failures.
    MaxRetries { last_error: String },
    /// Required config was absent.
    Config(String),
}

impl std::fmt::Display for LlmFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LlmFailure::Auth(e) => write!(f, "auth (401): {e}"),
            LlmFailure::MaxRetries { last_error } => {
                write!(f, "max retries exhausted — last error: {last_error}")
            }
            LlmFailure::Config(e) => write!(f, "config: {e}"),
        }
    }
}

/// Single-attempt error, before retry classification.
/// Not `Clone` — never rides a rung token.
#[derive(Debug)]
pub enum RawCallError {
    Http(String),
    Auth(String),
    RateLimit,
    Server { status: u16 },
    NoContent,
}

impl RawCallError {
    /// True if it's worth retrying after backoff.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            RawCallError::RateLimit | RawCallError::Http(_) | RawCallError::Server { .. }
        )
    }
}

impl std::fmt::Display for RawCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RawCallError::Http(e) => write!(f, "http: {e}"),
            RawCallError::Auth(e) => write!(f, "auth 401: {e}"),
            RawCallError::RateLimit => write!(f, "rate limited (429)"),
            RawCallError::Server { status } => write!(f, "server error {status}"),
            RawCallError::NoContent => write!(f, "no content in response"),
        }
    }
}

// ---------------------------------------------------------------------------
// raw_call — the bottom of the tower
//
// A single blocking HTTP POST to an OpenAI-compatible endpoint.
// Returns the assistant message content string, or a classified error.
//
// This is NOT a ladder — it has no states, no retry loop, no carried token.
// It is the leaf: one I/O primitive that the LlmCall ladder wraps.
// Below this is TCP/TLS/JSON. The ladder tower terminates here.
// ---------------------------------------------------------------------------

pub fn raw_call(config: &LlmConfig, messages: &[ChatMessage]) -> Result<String, RawCallError> {
    // Stub for now — bodies implemented when driving real calls.
    // The type signature is the contract; the impl is transport detail.
    let _ = (config, messages);
    Err(RawCallError::Http("not yet implemented".into()))
}

// ---------------------------------------------------------------------------
// LlmCall ladder
//
// Wraps raw_call with up to DEFAULT_MAX_ATTEMPTS attempts.
//
// States:
//   Pending(LlmRequest)   — one attempt in flight; carries attempt counter
//
// Terminals:
//   Success(String)       ✅  assistant message content
//   LlmError(LlmFailure)  ❌  auth failure, config error, or retries exhausted
//
// Error recovery:
//   Failed(Pending) => Pending   transient error — decrement counter, backoff, retry
//
// Termination: bounded by attempts_remaining in payload. Not structurally
// enforced by the type system (the compiler cannot prove counter → 0), but
// the ladder makes exhaustion an explicit verdict path — the counter reaching
// zero exits as LlmError(MaxRetries), not silent spin.
// ---------------------------------------------------------------------------

ladder!(LlmCall {
    carry { call_id: String }

    Pending(LlmRequest)
        => {
            Success(String)         // ✅ got text from the model
            | LlmError(LlmFailure)  // ❌ auth / config / retries exhausted
        }

    recover {
        // Transient HTTP error: exponential backoff + decrement counter.
        // No progress guard — a retry may legitimately resend identical payload.
        retry: Failed(Pending) => Pending
    }
});
