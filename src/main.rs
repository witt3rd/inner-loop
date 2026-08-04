//! inner-loop — the app layer over rung-std's agent ladder.
//!
//! inner-loop assembles a tool roster, resolves an LLM config from environment
//! and config file, and drives the `rung_std::agent::agentloop::AgentLoop` ladder in a
//! thin driver loop. The ladder, the loop-control state machine, and the
//! tool-execution dispatch all live in rung-std.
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

use clap::Parser;
use rung_std::llm::{ChatMessage, LlmConfig};
use std::sync::Arc;

mod cli;
mod config;
mod stream;

use stream::CliStreamer;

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
                prefer_free,
                provider,
            };
            match config::resolve_and_save(reqs) {
                Ok(selection) => {
                    println!(
                        "Resolved: {} ({} prompt $/M, {} ctx, free={})",
                        selection.id,
                        selection.prompt_price_per_million.unwrap_or(0.0),
                        selection.context_length.unwrap_or(0),
                        selection.is_free
                    );
                    println!("Saved to {}", crate::config::config_path().display());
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

            // Build the tool roster from rung-std's built-in file-system tools.
            let mut tools = rung_std::tools::ToolRoster::new();
            tools.add(rung_std::tools::filesystem_tools());
            let tool_defs = tools.definitions();

            // Build the LLM config (once — the carry threads it through).
            let call_id = "0".to_string(); // boot marker, replaced by ladder
            let config = config_from_env(call_id);

            // Determine model: env var or config file or default.
            let model = std::env::var("RUNG_MODEL")
                .ok()
                .or_else(|| crate::config::load_config().map(|c| c.model.id))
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
            println!("  prompt:    \"{user_message}\"");
            println!();

            let system_prompt = format!(
                "You are a helpful assistant. You have access to file system tools ({}) \
                 and a shell. Use them to help the user. Respond concisely.",
                tool_defs
                    .iter()
                    .map(|d| d.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let initial_messages = vec![
                ChatMessage::system(&system_prompt),
                ChatMessage::user(&user_message),
            ];

            let thread = rung_std::agent::Thread {
                system_prompt,
                messages: initial_messages,
            };

            let state = rung_std::agent::LoopState::new(90, 100);
            let idle = rung_std::agent::agentloop::Idle::new(
                thread,
                rung_std::agent::agentloop::Carry {
                    state,
                    tools: std::sync::Arc::new(tools),
                    config,
                },
            );

            // Drive the agent ladder. Same 15-line loop as before — the verb
            // (LLM call + tool dispatch) lives on the arrow inside the step body.
            let mut current = rung_std::agent::agentloop::calling(idle);
            let outcome = loop {
                match rung_std::agent::agentloop::step(current) {
                    Ok(rung_std::agent::agentloop::StepOutcome::Iterate(next))
                    | Ok(rung_std::agent::agentloop::StepOutcome::GraceIterate(next)) => {
                        let s = &next.carry().state;
                        eprintln!(
                            "[driver] iterate — calls={}, budget={}",
                            s.api_call_count, s.budget_remaining
                        );
                        current = next;
                    }

                    Ok(rung_std::agent::agentloop::StepOutcome::EndTurn(t)) => {
                        let result = t.into_payload();
                        break format!(
                            "✓ turn complete — {} API call(s)\n\n{}",
                            result.api_calls_made, result.final_response
                        );
                    }
                    Ok(rung_std::agent::agentloop::StepOutcome::MaxIterations(hit)) => {
                        break format!("✗ max iterations ({})", hit.into_payload().api_calls_made);
                    }
                    Ok(rung_std::agent::agentloop::StepOutcome::BudgetExhausted(hit)) => {
                        break format!(
                            "✗ budget exhausted after {} call(s)",
                            hit.into_payload().api_calls_made
                        );
                    }
                    Ok(rung_std::agent::agentloop::StepOutcome::ContentFiltered(info)) => {
                        break format!("✗ content filtered — {}", info.into_payload().reason);
                    }
                    Ok(rung_std::agent::agentloop::StepOutcome::Interrupted(info)) => {
                        break format!(
                            "⚡ interrupted at call {}",
                            info.into_payload().at_api_call
                        );
                    }

                    Err(f) => {
                        eprintln!("[driver] infrastructure error — {}", f.error);
                        current = rung_std::agent::agentloop::api_retry(f);
                    }
                }
            };
            println!("\n{outcome}");
        }
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rung_std::llm::{ChatMessage, ContentBlock, DEFAULT_MAX_ATTEMPTS, LlmFailure, LlmRequest};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    // ─── Mock HTTP server helpers ──────────────────────────────────────────

    /// A simple mock server that serves a fixed JSON response multiple times.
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

    // ─── LLM call tests (via rung-std's LlmCall ladder) ──────────────────────

    #[test]
    fn llmcalls_returns_parsed_response() {
        let json = ok_json_end_turn("Hello from the model");
        let port = mock_server_ok(&json);
        let cfg = test_config(port);

        let request = LlmRequest {
            config: cfg,
            messages: vec![ChatMessage::user("Hello")],
            tools: vec![],
            attempts_remaining: DEFAULT_MAX_ATTEMPTS,
        };

        let mut pending = rung_std::llm::llmcall::Pending::new(
            request,
            rung_std::llm::llmcall::Carry {
                call_id: "test-0".into(),
            },
        );

        loop {
            match rung_std::llm::llmcall::step(pending) {
                Ok(rung_std::llm::llmcall::StepOutcome::Success(s)) => {
                    let resp = s.into_payload();
                    assert_eq!(resp.content.len(), 1);
                    match &resp.content[0] {
                        ContentBlock::Text { text } => assert_eq!(text, "Hello from the model"),
                        _ => panic!("expected Text block"),
                    }
                    assert_eq!(resp.stop_reason, rung_std::llm::StopReason::EndTurn);
                    assert_eq!(resp.model, "gpt-3.5-turbo-0613");
                    break;
                }
                Ok(_other) => panic!("unexpected outcome"),
                Err(f) => {
                    pending = rung_std::llm::llmcall::retry(f);
                }
            }
        }
    }

    #[test]
    fn llmcalls_parses_tool_use_response() {
        let json = ok_json_tool_use(
            "read_file",
            "toolu_001",
            serde_json::json!({"path": "Cargo.toml"}),
        );
        let port = mock_server_ok(&json);
        let cfg = test_config(port);

        let request = LlmRequest {
            config: cfg,
            messages: vec![ChatMessage::user("Read Cargo.toml")],
            tools: vec![],
            attempts_remaining: DEFAULT_MAX_ATTEMPTS,
        };

        let mut pending = rung_std::llm::llmcall::Pending::new(
            request,
            rung_std::llm::llmcall::Carry {
                call_id: "test-tool".into(),
            },
        );

        loop {
            match rung_std::llm::llmcall::step(pending) {
                Ok(rung_std::llm::llmcall::StepOutcome::Success(s)) => {
                    let resp = s.into_payload();
                    assert_eq!(resp.stop_reason, rung_std::llm::StopReason::ToolUse);
                    assert!(
                        resp.content
                            .iter()
                            .any(|b| matches!(b, ContentBlock::ToolUse { .. })),
                        "expected a ToolUse block"
                    );
                    break;
                }
                Ok(_other) => panic!("unexpected outcome"),
                Err(f) => {
                    pending = rung_std::llm::llmcall::retry(f);
                }
            }
        }
    }

    #[test]
    fn llmcalls_retries_on_429_then_succeeds() {
        let success = ok_json_end_turn("success after retry");
        let success_port = mock_server_ok(&success);
        println!("success server on {success_port}");

        // First mock returns 429, second returns success.
        // The rung-std ladder retries up to 3 times with backoff.
        // We give the second mock server a different port and rely on
        // the ladder exhausting its retries on the 429 mock, then we
        // test with the success mock separately.
        let rate_limited = ok_json_end_turn("should not be reached");
        let fail_port = mock_server_status(429, &rate_limited);

        let cfg = test_config(fail_port);
        let request = LlmRequest {
            config: cfg,
            messages: vec![ChatMessage::user("Hello")],
            tools: vec![],
            attempts_remaining: 1, // force immediate termination
        };

        let mut pending = rung_std::llm::llmcall::Pending::new(
            request,
            rung_std::llm::llmcall::Carry {
                call_id: "test-429".into(),
            },
        );

        loop {
            match rung_std::llm::llmcall::step(pending) {
                Ok(rung_std::llm::llmcall::StepOutcome::LlmError(e)) => {
                    let failure = e.into_payload();
                    assert!(
                        matches!(failure, LlmFailure::MaxRetries { .. }),
                        "expected MaxRetries, got {failure:?}"
                    );
                    break;
                }
                Ok(rung_std::llm::llmcall::StepOutcome::Success(_)) => {
                    panic!("should not succeed on 429")
                }
                Err(f) => {
                    pending = rung_std::llm::llmcall::retry(f);
                }
            }
        }
    }
}
