//! inner-loop — the Hermes agent loop modeled as a rung ladder.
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
//! Defaults to OmniRoute at `http://localhost:20128/v1` with `auto/best-fast`.
//! Set `RUNG_API_URL`, `RUNG_MODEL`, `RUNG_MAX_TOKENS`, `RUNG_TIMEOUT_SECS` to
//! override.

use rung::ladder;
use rung_std::{
    ChatMessage, ContentBlock, DEFAULT_MAX_ATTEMPTS, LlmConfig, LlmFailure, LlmRequest,
    MessageContentBlock, ToolDefinition,
};
use std::sync::{Arc, OnceLock};

mod stream;
mod tools;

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
/// `call_id` is used by the streaming listener for per-request tracing.
/// Streaming is always enabled; set `RUNG_NO_STREAM=1` to disable for
/// non-TTY scenarios.
fn config_from_env(call_id: String) -> LlmConfig {
    let api_key = std::env::var("RUNG_API_KEY").expect("RUNG_API_KEY must be set");
    let no_stream = std::env::var("RUNG_NO_STREAM").is_ok();
    LlmConfig {
        base_url: std::env::var("RUNG_API_URL")
            .unwrap_or_else(|_| "http://localhost:20128/v1".into()),
        api_key,
        model: std::env::var("RUNG_MODEL").unwrap_or_else(|_| "auto/best-fast".into()),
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
        stream_listener: if no_stream {
            None
        } else {
            Some(Arc::new(CliStreamer::new(call_id)))
        },
    }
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
    eprintln!("══════════════════════════════════════════════════════════");
    eprintln!("  inner-loop — Hermes agent loop on rung + rung-std");
    eprintln!("══════════════════════════════════════════════════════════");

    // Initialize the tool registry before anything else — tools must be
    // available when the step body executes tool_use blocks.
    let registry = tools::default_registry();
    let tool_defs = registry.definitions();
    set_registry(registry);

    // Read configuration — panics if no API key.
    let model = std::env::var("RUNG_MODEL").unwrap_or_else(|_| "auto/best-fast".into());
    let streaming = std::env::var("RUNG_NO_STREAM").is_err();
    println!();
    println!("  model:     {model}");
    println!(
        "  url:       {}",
        std::env::var("RUNG_API_URL")
            .unwrap_or_else(|_| "http://localhost:20128/v1 (default)".into())
    );
    println!("  streaming: {streaming}");
    println!("  tools:     {}", tool_defs.len());

    let user_message = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "What files are in the current directory?".into());
    println!("  prompt:    \"{user_message}\"\n");

    // The system prompt is included as the first message so rung-std's
    // Anthropic path extracts it for the top-level `system` field.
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
                break format!("⚡ interrupted at call {}", info.into_payload().at_api_call);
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
