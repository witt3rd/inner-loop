//! LlmCall — re-exported from rung-std.
//!
//! The shape of this ladder was worked out here (in inner-loop) when we traced
//! the garden-ladders black-box LLM call through every step and error branch:
//! - the states (Pending → Success | LlmError)
//! - the error classification (retryable vs terminal)
//! - the recovery edge (backoff + decrement counter)
//! - the termination argument (counter reaching zero → MaxRetries verdict)
//! - raw_call as the explicit tower bottom
//!
//! The canonical implementation with working bodies, provider-aware routing
//! (Anthropic /v1/messages vs OpenAI /v1/chat/completions), and full param
//! parity (temperature, reasoning_level) now lives in rung-std.
//!
//! This module re-exports everything from rung-std so inner-loop callers work
//! without changes, and raw_call is no longer a stub.

pub use rung_std::{
    ChatMessage, DEFAULT_MAX_ATTEMPTS, LlmConfig, LlmFailure, LlmRequest,
    RawCallError, raw_call,
};

// The ladder!() macro generates a module named `llmcall` (lowercase of `LlmCall`).
pub use rung_std::llmcall;
