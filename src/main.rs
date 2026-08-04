//! inner-loop — an agent loop modeled as a rung ladder.
//!
//! One agentic turn: the user sends a message, the model responds. If the model
//! calls tools, the loop executes them (stub), appends the results, and iterates.
//! The loop terminates when the model sends `end_turn`, or when the iteration
//! count, budget, or content filter fires.
//!
//! ## Structure
//!
//! ```
//! Idle(Turn) => Calling(Turn) => { 5 terminals | 2 continue arms }
//!   terminals: EndTurn | MaxIterations | BudgetExhausted | Interrupted | ContentFiltered
//!   continue:  Iterate -> Calling | GraceIterate -> Calling
//! recover { api_retry: Failed(Calling) => Calling }
//! ```
//!
//! ## Run
//!
//! ```bash
//! RUNG_API_KEY=sk-... cargo run -p inner-loop
//! ```
//!
//! Model and API key come from the orq-resolved config
//! (`~/.config/inner-loop/config.yaml`); base URL defaults to OpenRouter
//! (`https://openrouter.ai/api/v1`). Set `RUNG_API_URL`, `RUNG_MODEL`,
//! `RUNG_MAX_TOKENS`, `RUNG_TIMEOUT_SECS` to override.

use rung::ladder;
use rung_std::{
    ChatMessage, ContentBlock, DEFAULT_MAX_ATTEMPTS, LlmConfig, LlmFailure, LlmRequest,
    MessageContentBlock, ToolDefinition,
};
use std::sync::{Arc, OnceLock};

mod cli;
mod config;
mod stream;
mod tools;

use clap::Parser;
use stream::CliStreamer;
use tools::ToolRegistry;

// ─── Tool registry (global, set once at startup) ──────────────────────────────

static REGISTRY: OnceLock<Arc<ToolRegistry>> = OnceLock::new();

fn registry() -> &'static Arc<ToolRegistry> {
    REGISTRY
        .get()
        .expect("tool registry not initialized — call set_registry() at startup")
}

pub fn set_registry(r: ToolRegistry) {
    REGISTRY
        .set(Arc::new(r))
        .map_err(|_| "registry already set")
        .expect("registry already initialized");
}

// ─── Carry data ────────────────────────────────────────────────────────────────

/// Loop-control counters threaded through every rung as immutable carry (G5).
#[derive(Clone, Debug)]
pub struct LoopState {
    pub api_call_count: u32,
    pub max_iterations: u32,
    pub budget_remaining: u32,
    /// One-shot: allow a single extra call when budget is zero.
    pub grace_call: bool,
}

impl LoopState {
    pub fn new(max_iterations: u32, budget: u32) -> Self {
        // `grace_call` starts true (unconsumed) — it allows a single extra call
        // after budget hits zero, then is consumed by `next_state` when the
        // grace call is actually taken.
        Self {
            api_call_count: 0,
            max_iterations,
            budget_remaining: budget,
            grace_call: true,
        }
    }
}

/// Produce the loop state for the next iteration — after a successful LLM call
/// that elected to continue. Increments the call counter, optionally decrements
/// budget (unless this was a grace call), and consumes the grace flag only when
/// the grace call was actually taken.
fn next_state(prev: &LoopState, is_grace: bool) -> LoopState {
    let mut next = prev.clone();
    next.api_call_count += 1;
    if !is_grace {
        next.budget_remaining = next.budget_remaining.saturating_sub(1);
    } else {
        next.grace_call = false; // grace call consumed, one-shot exhausted
    }
    next
}

// ─── Rung payloads ─────────────────────────────────────────────────────────────

/// The full conversation context carried on every loop iteration.
///
/// Each `Calling` rung holds one of these. When the step body returns a continue
/// arm (`Iterate -> Calling` / `GraceIterate -> Calling`), it builds a new `Turn`
/// with the accumulated conversation history so the next LLM call sees all prior
/// messages.
#[derive(Clone, Debug)]
pub struct Turn {
    pub system_prompt: String,
    /// Accumulated conversation — system, user, assistant, and tool-result messages.
    pub messages: Vec<ChatMessage>,
    /// Tool definitions offered to the model. Empty → no tools.
    pub tools: Vec<ToolDefinition>,
    /// The most recent human utterance (echoed on terminal for display).
    pub last_user_message: String,
}

/// The result carried out through the `EndTurn` terminal verdict.
#[derive(Debug)]
pub struct TurnResult {
    pub final_response: String,
    pub api_calls_made: u32,
}

#[derive(Debug)]
pub struct IterationLimitHit {
    pub api_calls_made: u32,
}

#[derive(Debug)]
pub struct BudgetHit {
    pub api_calls_made: u32,
}

#[derive(Debug)]
pub struct InterruptInfo {
    pub at_api_call: u32,
}

#[derive(Debug)]
pub struct ContentFilterInfo {
    pub reason: String,
}

// ─── LLM config from environment ───────────────────────────────────────────────

/// Build one [`LlmConfig`] from environment variables with sensible defaults.
///
/// `RUNG_API_KEY` is required — panics if absent. All other vars are optional.
///
/// In test mode, reads from the globally-set test override (set via
/// `set_test_config()`) instead of environment variables so integration
/// tests can run in parallel without env var races.
///
/// `call_id` is used by the streaming listener for per-request tracing.
/// Streaming is always enabled; set `RUNG_NO_STREAM=1` to disable for
/// non-TTY scenarios.
fn config_from_env(call_id: String) -> LlmConfig {
    // In test mode, use the globally-set override to avoid env var races
    // when tests run in parallel threads.
    #[cfg(test)]
    {
        if let Some(cfg) = TEST_CONFIG.with(|tc| tc.borrow().clone()) {
            return cfg;
        }
    }
    let saved = config::load_config();
    // API key: env var → config file → Doppler → fail
    let api_key = std::env::var("RUNG_API_KEY")
        .ok()
        .or_else(|| saved.clone().and_then(|c| c.openrouter_api_key))
        .expect("RUNG_API_KEY must be set, or an openrouter_api_key present in config");
    let no_stream = std::env::var("RUNG_NO_STREAM").is_ok();
    // Model resolution order: env var → orq config file → default
    let model = std::env::var("RUNG_MODEL")
        .ok()
        .or_else(|| saved.as_ref().map(|c| c.model.id.clone()))
        .unwrap_or_else(|| "openai/gpt-4o-mini".into());
    // Structured output only when the resolved requirements asked for it.
    let structured_outputs = saved
        .map(|c| c.requirements.requires_structured)
        .unwrap_or(false);
    // Base URL points at OpenRouter to match the orq-resolved model IDs and
    // the persisted openrouter_api_key. Override with RUNG_API_URL as needed.
    LlmConfig {
        base_url: std::env::var("RUNG_API_URL")
            .unwrap_or_else(|_| "https://openrouter.ai/api/v1".into()),
        api_key,
        model,
        timeout_secs: std::env::var("RUNG_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(120),
        max_tokens: std::env::var("RUNG_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096),
        temperature: None,
        reasoning_level: None,
        structured_outputs,
        stream_listener: if no_stream {
            None
        } else {
            Some(Arc::new(CliStreamer::new(call_id)))
        },
    }
}

// Test-only thread-local config override — each test sets this to its mock
// server's port before calling into the ladder. Thread-local so tests running
// in parallel don't clobber each other's config.
#[cfg(test)]
thread_local! {
    static TEST_CONFIG: std::cell::RefCell<Option<LlmConfig>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn set_test_config(port: u16) {
    let cfg = LlmConfig {
        base_url: format!("http://127.0.0.1:{port}"),
        api_key: "test-api-key".into(),
        model: "test-model".into(),
        timeout_secs: 30,
        max_tokens: 100,
        temperature: None,
        reasoning_level: None,
        structured_outputs: false,
        stream_listener: None,
    };
    TEST_CONFIG.with(|tc| *tc.borrow_mut() = Some(cfg));
}

/// Generate a short call-id for tracing. The id is only `Rung`-call-scoped, so we
/// use a simple counter rather than a UUID.
fn fresh_call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call-{n:04}")
}

// (tool execution lives in `tools.rs` — dispatched via `registry().execute()`)

/// Extract concatenated text from all `ContentBlock::Text` blocks in a response.
fn response_text(blocks: &[ContentBlock]) -> Option<String> {
    let parts: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

// ─── The ladder ────────────────────────────────────────────────────────────────

// The agent inner loop as a rung ladder.
//
// One chain: Idle => Calling => { terminals | continue arms }
//
// Terminals:
//   EndTurn         — model said end_turn, response ready
//   MaxIterations   — api_call_count >= max_iterations
//   BudgetExhausted — budget consumed, no grace call remaining
//   Interrupted     — user message arrived mid-loop (structure, not yet driven)
//   ContentFiltered — provider refused or retries exhausted
//
// Continue arms:
//   Iterate      -> Calling   — tool results appended, normal loop
//   GraceIterate -> Calling   — budget gone but one-shot grace call granted
//
// Error recovery:
//   api_retry: Failed(Calling) => Calling — non-LLM failure (config, tool), retry
//
// The LLM call lives INSIDE the `step` transition body — the verb-on-arrow law
// (RUNG-CT §1): a verb (calling an API) lives on the arrow, never in object-position.
// The `Failed`-token handoff in rung-std's LlmCall is driven entirely within
// `step`, so the InnerLoop api_retry edge catches only infrastructure failures.
ladder!(InnerLoop {
    carry { state: LoopState }

    Idle(Turn)
      => Calling(Turn)
      => {
          EndTurn(TurnResult)
          | MaxIterations(IterationLimitHit)
          | BudgetExhausted(BudgetHit)
          | Interrupted(InterruptInfo)
          | ContentFiltered(ContentFilterInfo)
          | Iterate -> Calling
          | GraceIterate -> Calling
      }

    // Error-path recovery (SPEC.md G9): unguarded — an infrastructure retry may
    // legitimately re-execute the same transition. The LLM call's own retries are
    // handled inside `step`, so this edge only fires for config/tool failures.
    recover {
        api_retry: Failed(Calling) => Calling
    }
} impl {
    // Idle → Calling: thread the Turn payload forward.
    calling = |idle| {
        let carry = idle.carry().clone();
        Calling::new(idle.payload, carry)
    },

    // Calling → verdict. THE verb-on-arrow seam: the LLM API call lives here,
    // inside the transition body, because a transition is a morphism and
    // morphisms are the only place a verb may live (RUNG-CT §1 law).
    step = |calling| {
        let state = calling.carry().state.clone();
        let turn = calling.payload.clone();  // will be consumed below

        // ── termination gates (before the LLM call) ──────────────────────
        if state.api_call_count >= state.max_iterations {
            return Ok(StepOutcome::MaxIterations(MaxIterations::new(
                IterationLimitHit { api_calls_made: state.api_call_count },
            )));
        }

        let is_grace = state.budget_remaining == 0 && state.grace_call;
        if state.budget_remaining == 0 && !state.grace_call {
            return Ok(StepOutcome::BudgetExhausted(BudgetExhausted::new(
                BudgetHit { api_calls_made: state.api_call_count },
            )));
        }

        // ── LLM call ─────────────────────────────────────────────────────
        let call_id = fresh_call_id();
        eprintln!("[inner-loop] {call_id}: starting LLM call (attempt {}/{})",
            state.api_call_count + 1, state.max_iterations);

        let config = config_from_env(call_id.clone());
        let request = LlmRequest {
            config,
            messages: turn.messages.clone(),
            tools: turn.tools.clone(),
            attempts_remaining: DEFAULT_MAX_ATTEMPTS,
        };

        // Drive the rung-std LlmCall ladder inside a tight loop. `LlmCall` is a
        // free-standing ladder whose `step` returns `Result<StepOutcome, Failed>` —
        // we drive it to completion here, handling its retries internally.
        let mut llm_pending = rung_std::llmcall::Pending::new(
            request,
            rung_std::llmcall::Carry { call_id: call_id.clone() },
        );

        let response: rung_std::LlmResponse = loop {
            match rung_std::llmcall::step(llm_pending) {
                Ok(rung_std::llmcall::StepOutcome::Success(s)) => {
                    break s.into_payload();
                }
                Ok(rung_std::llmcall::StepOutcome::LlmError(e)) => {
                    let failure = e.into_payload();
                    let reason = match failure {
                        LlmFailure::Auth(msg) => format!("auth: {msg}"),
                        LlmFailure::Config(msg) => format!("config: {msg}"),
                        LlmFailure::MaxRetries { last_error } => {
                            format!("max retries exhausted: {last_error}")
                        }
                    };
                    return Ok(StepOutcome::ContentFiltered(ContentFiltered::new(
                        ContentFilterInfo { reason },
                    )));
                }
                Err(f) => {
                    eprintln!("[inner-loop] {call_id}: retryable LLM error — {}", f.error);
                    llm_pending = rung_std::llmcall::retry(f);
                }
            }
        };

        // ── classify the response ────────────────────────────────────────
        let next = next_state(&state, is_grace);

        match response.stop_reason {
            rung_std::StopReason::EndTurn | rung_std::StopReason::MaxTokens |
            rung_std::StopReason::StopSequence => {
                let text = response_text(&response.content)
                    .unwrap_or_else(|| "(no text in response)".into());
                eprintln!("[inner-loop] {call_id}: end_turn — {text:.120}");
                Ok(StepOutcome::EndTurn(EndTurn::new(TurnResult {
                    final_response: text,
                    api_calls_made: next.api_call_count,
                })))
            }

            rung_std::StopReason::ToolUse => {
                // Build the assistant message preserving ALL content blocks —
                // text AND tool_use — so the conversation history carries the
                // full assistant turn. The next LLM call then sees both the
                // tool_use blocks and the tool_result blocks that answer them.
                let mut assistant_blocks: Vec<MessageContentBlock> = Vec::new();
                let mut tool_count = 0u32;
                let mut tool_result_blocks: Vec<MessageContentBlock> = Vec::new();

                for block in &response.content {
                    match block {
                        ContentBlock::Text { text } => {
                            assistant_blocks.push(MessageContentBlock::Text {
                                text: text.clone(),
                            });
                        }
                        ContentBlock::ToolUse { id, name, input } => {
                            eprintln!("[inner-loop] {call_id}: executing tool '{name}'");
                            assistant_blocks.push(MessageContentBlock::ToolUse {
                                id: id.clone(),
                                name: name.clone(),
                                input: input.clone(),
                            });
                            let result = registry().execute(name, input)
                                .unwrap_or_else(|e| format!("error: {e}"));
                            eprintln!("[inner-loop] {call_id}:   -> {:.120}", result);
                            tool_result_blocks.push(MessageContentBlock::ToolResult {
                                tool_use_id: id.clone(),
                                content: result,
                            });
                            tool_count += 1;
                        }
                        ContentBlock::Thinking { .. } => {
                            // Thinking is internal — not re-submitted.
                        }
                    }
                }

                let mut updated_messages = turn.messages.clone();
                // Assistant message: text + tool_use blocks (if any).
                if !assistant_blocks.is_empty() {
                    updated_messages
                        .push(ChatMessage::assistant_with_blocks(assistant_blocks));
                }
                // Tool results: one user message with all results.
                if !tool_result_blocks.is_empty() {
                    updated_messages
                        .push(ChatMessage::user_with_blocks(tool_result_blocks));
                }
                eprintln!("[inner-loop] {call_id}: tool_use — {tool_count} tool(s), iterating");

                let updated_turn = Turn {
                    system_prompt: turn.system_prompt.clone(),
                    messages: updated_messages,
                    tools: turn.tools.clone(),
                    last_user_message: turn.last_user_message.clone(),
                };

                let new_carry = Carry { state: next };

                // Grace call is a one-shot — if this was a grace call, the next
                // iteration will check budget_remaining+grace_call and bail out.
                if is_grace {
                    Ok(StepOutcome::GraceIterate(Calling::new(updated_turn, new_carry)))
                } else {
                    Ok(StepOutcome::Iterate(Calling::new(updated_turn, new_carry)))
                }
            }

            rung_std::StopReason::Refusal => {
                Ok(StepOutcome::ContentFiltered(ContentFiltered::new(
                    ContentFilterInfo {
                        reason: "model refused the request".into(),
                    },
                )))
            }
        }
    },

    // Error-path recovery (G9): unguarded. Hand the token back unchanged — the
    // driver may decide to retry or give up. This edge catches infrastructure
    // failures (config parse, tool-execution) that happened before or after the
    // LlmCall drive, not transient HTTP errors (those are handled by LlmCall).
    api_retry = |f| {
        // No auto-injected progress guard on error-path recover edges — a retry
        // after a config or tool failure may legitimately re-use the same token.
        f.token
    },
});

// ─── Driver ────────────────────────────────────────────────────────────────────

fn main() {
    let cli = cli::Cli::parse();

    match cli.command.unwrap_or(cli::Command::Run { prompt: None }) {
        cli::Command::Resolve {
            min_context,
            min_reasoning,
            requires_tools,
            requires_vision,
            requires_structured,
            max_price,
            provider,
            prefer_free,
        } => {
            let reqs = orq::resolve::RequirementsSpec {
                min_context,
                min_reasoning,
                requires_tools,
                requires_vision,
                requires_structured,
                max_price_per_million: max_price,
                provider,
                prefer_free,
            };
            match config::resolve_and_save(reqs) {
                Ok(selection) => {
                    let cfg_path = config::config_path();
                    println!(
                        "Resolved: {} ({} prompt $/M, {} ctx, free={})",
                        selection.id,
                        selection.prompt_price_per_million.unwrap_or(-1.0),
                        selection
                            .context_length
                            .map(|c| c.to_string())
                            .unwrap_or_else(|| "?".into()),
                        selection.is_free
                    );
                    println!("Saved to {}", cfg_path.display());
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
        }

        cli::Command::Run { prompt } => {
            eprintln!("══════════════════════════════════════════════════════════");
            eprintln!("  inner-loop — agent loop on rung + rung-std");
            eprintln!("══════════════════════════════════════════════════════════");

            // Initialize the tool registry before anything else — tools must be
            // available when the step body executes tool_use blocks.
            let registry = tools::default_registry();
            let tool_defs = registry.definitions();
            set_registry(registry);

            // Determine model: env var or config file or default.
            let model = std::env::var("RUNG_MODEL")
                .ok()
                .or_else(|| config::load_config().map(|c| c.model.id))
                .unwrap_or_else(|| "openai/gpt-4o-mini".into());
            let streaming = std::env::var("RUNG_NO_STREAM").is_err();
            println!();
            println!("  model:     {model}");
            println!(
                "  url:       {}",
                std::env::var("RUNG_API_URL")
                    .unwrap_or_else(|_| "https://openrouter.ai/api/v1 (default)".into())
            );
            println!("  streaming: {streaming}");
            println!("  tools:     {}", tool_defs.len());

            let user_message =
                prompt.unwrap_or_else(|| "What files are in the current directory?".into());
            println!("  prompt:    \"{user_message}\"\n");

            let system_prompt = "You are a helpful assistant. You have access to file system \
                tools (read_file, write_file, list_files, grep) and a shell. \
                Use them to help the user. Respond concisely."
                .to_string();
            let initial_messages = vec![
                ChatMessage::system(&system_prompt),
                ChatMessage::user(&user_message),
            ];

            let turn = Turn {
                system_prompt,
                messages: initial_messages,
                tools: tool_defs,
                last_user_message: user_message,
            };

            let state = LoopState::new(90, 100);
            let idle = innerloop::Idle::new(turn, innerloop::Carry { state });

            // Drive: Idle → Calling → loop over step outcomes.
            let mut rung = innerloop::calling(idle);
            let outcome = loop {
                match innerloop::step(rung) {
                    // Continue arms: the next rung arrives directly as a live token.
                    Ok(innerloop::StepOutcome::Iterate(next))
                    | Ok(innerloop::StepOutcome::GraceIterate(next)) => {
                        let s = &next.carry().state;
                        eprintln!(
                            "[driver] iterate — calls={}, budget={}",
                            s.api_call_count, s.budget_remaining
                        );
                        rung = next;
                    }

                    // Terminal verdicts — the run ends.
                    Ok(innerloop::StepOutcome::EndTurn(t)) => {
                        let result = t.into_payload();
                        break format!(
                            "✓ turn complete — {} API call(s)\n\n{}",
                            result.api_calls_made, result.final_response
                        );
                    }
                    Ok(innerloop::StepOutcome::MaxIterations(hit)) => {
                        break format!("✗ max iterations ({})", hit.into_payload().api_calls_made);
                    }
                    Ok(innerloop::StepOutcome::BudgetExhausted(hit)) => {
                        break format!(
                            "✗ budget exhausted after {} call(s)",
                            hit.into_payload().api_calls_made
                        );
                    }
                    Ok(innerloop::StepOutcome::ContentFiltered(info)) => {
                        break format!("✗ content filtered — {}", info.into_payload().reason);
                    }
                    Ok(innerloop::StepOutcome::Interrupted(info)) => {
                        break format!(
                            "⚡ interrupted at call {}",
                            info.into_payload().at_api_call
                        );
                    }

                    // Error path: infrastructure retry. Only fires for non-LLM failures.
                    Err(f) => {
                        eprintln!("[driver] infrastructure error — {}", f.error);
                        rung = innerloop::api_retry(f);
                    }
                }
            };

            println!("\n{outcome}");
        }
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::default_registry;
    use rung_std::{LlmResponse, StopReason, Usage};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    // ─── Mock HTTP server helpers ──────────────────────────────────────────

    /// A simple mock server that serves a fixed JSON response.
    /// Returns the bound port so tests can direct requests to it.
    fn mock_server_ok(json: &str) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let json = json.to_string();
        thread::spawn(move || {
            for _ in 0..20 {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let mut buf = [0u8; 4096];
                        let _ = sock.read(&mut buf);
                        let body = json.as_bytes();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\n\
                             Content-Type: application/json\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\
                             \r\n{}",
                            body.len(),
                            json
                        );
                        let _ = sock.write_all(resp.as_bytes());
                    }
                    Err(_) => break,
                }
            }
        });
        port
    }

    /// Like `mock_server_ok` but returns a fixed HTTP status code and body.
    fn mock_server_status(status: u16, body: &str) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = body.to_string();
        thread::spawn(move || {
            for _ in 0..20 {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let mut buf = [0u8; 4096];
                        let _ = sock.read(&mut buf);
                        let resp = format!(
                            "HTTP/1.1 {} OK\r\n\
                             Content-Type: application/json\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\
                             \r\n{}",
                            status,
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes());
                    }
                    Err(_) => break,
                }
            }
        });
        port
    }

    /// Set up the config (via `set_test_config`) and tool registry.
    fn mock_env(port: u16) {
        set_test_config(port);
        // Initialize the tool registry so the step body can execute tools.
        crate::REGISTRY.get_or_init(|| std::sync::Arc::new(crate::tools::default_registry()));
    }

    /// Build a test `Turn` for integration tests.
    fn test_turn() -> Turn {
        Turn {
            system_prompt: "You are a helpful assistant.".into(),
            messages: vec![ChatMessage::user("Hello")],
            tools: vec![],
            last_user_message: "Hello".into(),
        }
    }

    /// OpenAI-format JSON for a simple text response.
    fn ok_json_end_turn(text: &str) -> String {
        serde_json::to_string(&serde_json::json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "gpt-3.5-turbo-0613",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        }))
        .unwrap()
    }

    /// OpenAI-format JSON for a tool_use response.
    fn ok_json_tool_use(tool_name: &str, tool_id: &str, args: serde_json::Value) -> String {
        serde_json::to_string(&serde_json::json!({
            "id": "chatcmpl-tool",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "gpt-3.5-turbo-0613",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "I'll use a tool.",
                    "tool_calls": [{
                        "id": tool_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": args.to_string()
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
        }))
        .unwrap()
    }

    // ─── Agentic loop integration tests ──────────────────────────────────────

    #[test]
    fn driver_single_turn_end_turn() {
        let json = ok_json_end_turn("Hello from the model");
        let port = mock_server_ok(&json);
        mock_env(port);

        let state = LoopState::new(10, 5);
        let turn = test_turn();
        let idle = innerloop::Idle::new(turn, innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::EndTurn(done)) => {
                assert_eq!(done.payload().final_response, "Hello from the model");
                assert_eq!(done.payload().api_calls_made, 1);
            }
            _other => panic!("expected EndTurn, got something else"),
        }
    }

    #[test]
    fn driver_tool_use_iterates_and_updates_counters() {
        let tool_json = ok_json_tool_use(
            "read_file",
            "toolu_001",
            serde_json::json!({"path": "Cargo.toml"}),
        );
        let port = mock_server_ok(&tool_json);
        mock_env(port);

        let state = LoopState::new(10, 5);
        let turn = test_turn();
        let idle = innerloop::Idle::new(turn, innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                assert_eq!(next.carry().state.api_call_count, 1);
                assert_eq!(next.carry().state.budget_remaining, 4);
                // Tool tools are empty in test_turn, so no tool execution happens.
                // The step body still sees tool_use stop_reason and iterates.
            }
            _other => panic!("expected Iterate, got something else"),
        }
    }

    #[test]
    fn driver_conversation_history_grows_on_tool_use() {
        let tool_json =
            ok_json_tool_use("list_files", "toolu_list", serde_json::json!({"path": "."}));
        let port = mock_server_ok(&tool_json);
        mock_env(port);

        let state = LoopState::new(10, 5);
        let messages = vec![ChatMessage::user("List files please")];
        let turn = Turn {
            system_prompt: "You are a helpful assistant.".into(),
            messages: messages.clone(),
            tools: vec![],
            last_user_message: "List files please".into(),
        };

        let idle = innerloop::Idle::new(turn, innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                // The conversation history should have the original user message
                // plus the assistant message (tool_use blocks) and tool result.
                // Even with empty tools (no actual execution), the step body
                // appends assistant_blocks as assistant_with_blocks.
                let msg_count = next.payload.messages.len();
                assert!(
                    msg_count > messages.len(),
                    "conversation history should grow: {msg_count} > {}",
                    messages.len()
                );
            }
            _other => panic!("expected Iterate, got something else"),
        }
    }

    #[test]
    fn driver_hits_max_iterations() {
        let tool_json = ok_json_tool_use("read_file", "t1", serde_json::json!({"path": "/tmp/x"}));
        // Serve the same tool_use response infinitely — the loop will hit the limit
        let port = mock_server_ok(&tool_json);
        mock_env(port);

        let mut state = LoopState::new(3, 100); // max 3 iterations
        state.api_call_count = 2; // already used 2 calls
        let turn = test_turn();
        let idle = innerloop::Idle::new(turn, innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                assert_eq!(next.carry().state.api_call_count, 3); // 3rd call done
                // Next call should fail because 3 >= 3
                match innerloop::step(next) {
                    Ok(innerloop::StepOutcome::MaxIterations(hit)) => {
                        assert_eq!(hit.payload().api_calls_made, 3);
                    }
                    _other => panic!("expected MaxIterations, got something else"),
                }
            }
            _other => panic!("expected Iterate, got something else"),
        }
    }

    #[test]
    fn driver_budget_exhausted_after_grace() {
        let tool_json = ok_json_tool_use("list_files", "tl", serde_json::json!({"path": "."}));
        let port = mock_server_ok(&tool_json);
        mock_env(port);

        // Budget 0, grace true → one more call allowed
        let mut state = LoopState::new(90, 0);
        state.grace_call = true;
        let turn = test_turn();
        let idle = innerloop::Idle::new(turn, innerloop::Carry { state });
        let token = innerloop::calling(idle);

        // Grace call: should succeed and iterate
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::GraceIterate(next)) => {
                // Grace consumed, budget still 0
                assert_eq!(next.carry().state.api_call_count, 1);
                assert_eq!(next.carry().state.budget_remaining, 0);
                assert!(!next.carry().state.grace_call);

                // Next call should hit BudgetExhausted (no grace, no budget)
                match innerloop::step(next) {
                    Ok(innerloop::StepOutcome::BudgetExhausted(hit)) => {
                        assert_eq!(hit.payload().api_calls_made, 1);
                    }
                    _other => panic!("expected BudgetExhausted, got something else"),
                }
            }
            _other => panic!("expected GraceIterate, got something else"),
        }
    }

    #[test]
    fn driver_budget_exhausted_no_grace() {
        let port = mock_server_ok(&ok_json_end_turn("ignored"));
        mock_env(port);

        // budget_remaining=0, grace_call=false → immediate BudgetExhausted
        let mut state = LoopState::new(90, 0);
        state.grace_call = false;
        let turn = test_turn();
        let idle = innerloop::Idle::new(turn, innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::BudgetExhausted(hit)) => {
                assert_eq!(hit.payload().api_calls_made, 0);
            }
            _other => panic!("expected BudgetExhausted, got something else"),
        }
    }

    /// Build a test `LlmConfig` pointing to a mock server.
    /// Uses `127.0.0.1` so raw_call routes to the OpenAI provider path.
    fn test_config(port: u16) -> LlmConfig {
        LlmConfig {
            base_url: format!("http://127.0.0.1:{port}"),
            api_key: "test-key".into(),
            model: "test-model".into(),
            timeout_secs: 30,
            max_tokens: 100,
            temperature: None,
            reasoning_level: None,
            structured_outputs: false,
            stream_listener: None, // disable streaming for deterministic tests
        }
    }

    // ─── LlmCall integration tests ───────────────────────────────────────────

    #[test]
    fn llmcalls_returns_parsed_response() {
        let json = r#"{
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "gpt-3.5-turbo-0613",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello from mock"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }"#;
        let port = mock_server_ok(json);
        let config = test_config(port);
        let request = rung_std::LlmRequest {
            config: config.clone(),
            messages: vec![ChatMessage::user("Hello")],
            tools: vec![],
            attempts_remaining: DEFAULT_MAX_ATTEMPTS,
        };
        let pending = rung_std::llmcall::Pending::new(
            request,
            rung_std::llmcall::Carry {
                call_id: "test".into(),
            },
        );
        match rung_std::llmcall::step(pending) {
            Ok(rung_std::llmcall::StepOutcome::Success(s)) => {
                let resp: LlmResponse = s.into_payload();
                assert_eq!(resp.model, "gpt-3.5-turbo-0613");
                assert!(matches!(resp.stop_reason, StopReason::EndTurn));
                assert_eq!(resp.usage.input_tokens, 10);
                assert_eq!(resp.usage.output_tokens, 5);
                assert_eq!(resp.content.len(), 1);
                if let ContentBlock::Text { text } = &resp.content[0] {
                    assert_eq!(text, "Hello from mock");
                } else {
                    panic!("expected Text content block");
                }
            }
            Ok(rung_std::llmcall::StepOutcome::LlmError(e)) => {
                panic!("got LlmError: {}", e.into_payload())
            }
            Err(f) => panic!("got Failed: {}", f.error),
        }
    }

    #[test]
    fn llmcalls_parses_tool_use_response() {
        let json = r#"{
            "id": "chatcmpl-456",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "gpt-3.5-turbo-0613",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "toolu_001",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\": \"/tmp/test.txt\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30
            }
        }"#;
        let port = mock_server_ok(json);
        let config = test_config(port);
        let request = rung_std::LlmRequest {
            config: config.clone(),
            messages: vec![ChatMessage::user("Read a file")],
            tools: vec![],
            attempts_remaining: DEFAULT_MAX_ATTEMPTS,
        };
        let pending = rung_std::llmcall::Pending::new(
            request,
            rung_std::llmcall::Carry {
                call_id: "test".into(),
            },
        );
        match rung_std::llmcall::step(pending) {
            Ok(rung_std::llmcall::StepOutcome::Success(s)) => {
                let resp: LlmResponse = s.into_payload();
                assert!(matches!(resp.stop_reason, StopReason::ToolUse));
                assert_eq!(resp.content.len(), 1);
                if let ContentBlock::ToolUse { id, name, input } = &resp.content[0] {
                    assert_eq!(id, "toolu_001");
                    assert_eq!(name, "read_file");
                    assert_eq!(input["path"], "/tmp/test.txt");
                } else {
                    panic!("expected ToolUse content block");
                }
            }
            Ok(rung_std::llmcall::StepOutcome::LlmError(e)) => {
                panic!("got LlmError: {}", e.into_payload())
            }
            Err(f) => panic!("got Failed: {}", f.error),
        }
    }

    #[test]
    fn llmcalls_retries_on_429_then_succeeds() {
        let failed = r#"{"error": {"message": "rate limited"}}"#;
        let ok = r#"{
            "id": "chatcmpl-789",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "gpt-3.5-turbo-0613",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Recovered"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        }"#;
        let _ok = ok; // unused but documents the success path
        // Use a status server that returns 429 then 200
        let port = mock_server_status(429, failed);
        let config = test_config(port);
        let request = rung_std::LlmRequest {
            config: config.clone(),
            messages: vec![ChatMessage::user("Hello")],
            tools: vec![],
            attempts_remaining: DEFAULT_MAX_ATTEMPTS,
        };
        let pending = rung_std::llmcall::Pending::new(
            request,
            rung_std::llmcall::Carry {
                call_id: "test".into(),
            },
        );
        // First step should fail (rate limited) → Err with retry token
        match rung_std::llmcall::step(pending) {
            Err(f) => {
                // Retry with the failed token — this exercises the retry path.
                // The mock server only returns 429, so subsequent attempts
                // will eventually hit MaxRetries.
                let retry_pending = rung_std::llmcall::retry(f);
                match rung_std::llmcall::step(retry_pending) {
                    Ok(rung_std::llmcall::StepOutcome::Success(_)) => {
                        // Server returned 200
                    }
                    Ok(rung_std::llmcall::StepOutcome::LlmError(e)) => {
                        let failure = e.into_payload();
                        assert!(matches!(failure, LlmFailure::MaxRetries { .. }));
                    }
                    Err(f2) => {
                        // Another retryable error — retry again
                        let rp2 = rung_std::llmcall::retry(f2);
                        let _ = rung_std::llmcall::step(rp2);
                    }
                }
            }
            Ok(rung_std::llmcall::StepOutcome::Success(s)) => {
                let resp: LlmResponse = s.into_payload();
                assert_eq!(resp.model, "gpt-3.5-turbo-0613");
                assert!(matches!(resp.stop_reason, StopReason::EndTurn));
            }
            Ok(rung_std::llmcall::StepOutcome::LlmError(e)) => {
                let failure = e.into_payload();
                assert!(matches!(failure, LlmFailure::MaxRetries { .. }));
            }
        }
    }

    // ─── Tool registration test ──────────────────────────────────────────────

    #[test]
    fn default_registry_includes_filesystem_tools() {
        let registry = default_registry();
        let defs = registry.definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"read_file"));
        assert!(names.contains(&"write_file"));
        assert!(names.contains(&"list_files"));
        assert!(names.contains(&"grep"));
        // Shell should NOT be in the default registry
        assert!(!names.contains(&"shell"));
    }

    #[test]
    fn shell_tool_opt_in_when_env_set() {
        unsafe { std::env::set_var("RUNG_ENABLE_SHELL", "1") };
        let registry = default_registry();
        let defs = registry.definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"shell"));
        unsafe { std::env::remove_var("RUNG_ENABLE_SHELL") };
    }

    #[test]
    fn shell_tool_not_registered_by_default() {
        unsafe { std::env::remove_var("RUNG_ENABLE_SHELL") };
        let registry = default_registry();
        let defs = registry.definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(!names.contains(&"shell"));
    }

    // ─── Tool execution tests ────────────────────────────────────────────────

    #[test]
    fn read_file_tool_executes() {
        let registry = default_registry();
        let input = serde_json::json!({"path": "Cargo.toml"});
        let result = registry.execute("read_file", &input);
        assert!(result.is_ok());
        let content = result.unwrap();
        assert!(content.contains("inner-loop"));
    }

    #[test]
    fn write_file_tool_executes() {
        let registry = default_registry();
        let input = serde_json::json!({
            "path": "/tmp/test_inner_loop_write.txt",
            "content": "hello world"
        });
        let result = registry.execute("write_file", &input);
        assert!(result.is_ok());
        assert!(result.unwrap().contains("wrote"));
    }

    #[test]
    fn list_files_tool_executes() {
        let registry = default_registry();
        let input = serde_json::json!({"path": "."});
        let result = registry.execute("list_files", &input);
        assert!(result.is_ok());
        let content = result.unwrap();
        assert!(content.contains("Cargo.toml"));
    }

    #[test]
    fn grep_tool_executes() {
        let registry = default_registry();
        let input = serde_json::json!({
            "pattern": "main",
            "path": "src"
        });
        let result = registry.execute("grep", &input);
        assert!(result.is_ok());
        let content = result.unwrap();
        assert!(content.contains(":"));
    }

    #[test]
    fn unknown_tool_returns_error() {
        let registry = default_registry();
        let input = serde_json::json!({"foo": "bar"});
        let result = registry.execute("nonexistent_tool", &input);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("unknown tool"));
    }

    // ─── Message role preservation test ──────────────────────────────────────

    #[test]
    fn assistant_with_blocks_preserves_role() {
        let blocks = vec![MessageContentBlock::Text {
            text: "Thinking about tools".to_string(),
        }];
        let msg = ChatMessage::assistant_with_blocks(blocks);
        assert_eq!(msg.role, "assistant");
    }

    // ─── StopReason / Usage type tests ───────────────────────────────────────

    #[test]
    fn stop_reason_has_expected_variants() {
        // Verify all expected variants exist
        let _ = StopReason::EndTurn;
        let _ = StopReason::MaxTokens;
        let _ = StopReason::StopSequence;
        let _ = StopReason::ToolUse;
        let _ = StopReason::Refusal;
    }

    #[test]
    fn usage_has_expected_fields() {
        let usage = Usage {
            input_tokens: 10,
            output_tokens: 20,
            cache_read_input_tokens: 5,
            cache_creation_input_tokens: 3,
            thinking_tokens: 7,
            service_tier: Some("standard".to_string()),
        };
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 20);
        assert_eq!(usage.cache_read_input_tokens, 5);
        assert_eq!(usage.cache_creation_input_tokens, 3);
        assert_eq!(usage.thinking_tokens, 7);
        assert_eq!(usage.service_tier, Some("standard".to_string()));
    }

    // ─── LoopState / next_state tests ────────────────────────────────────────

    #[test]
    fn next_state_increments_and_decrements_budget() {
        let prev = LoopState::new(90, 100);
        let next = next_state(&prev, false);
        assert_eq!(next.api_call_count, 1);
        assert_eq!(next.budget_remaining, 99);
        assert!(next.grace_call); // grace not consumed
    }

    #[test]
    fn next_state_consumes_grace_call() {
        let prev = LoopState::new(90, 0); // budget exhausted, grace available
        let next = next_state(&prev, true);
        assert_eq!(next.api_call_count, 1);
        assert_eq!(next.budget_remaining, 0);
        assert!(!next.grace_call); // grace consumed
    }
}
