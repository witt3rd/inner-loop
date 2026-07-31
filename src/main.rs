use rung::ladder;
use rung_std::ChatMessage;

// ─── Data types ────────────────────────────────────────────────────────────────

/// Everything the loop threads across iterations: static LLM configuration
/// plus mutable counter state.
#[derive(Clone, Debug)]
pub struct LoopState {
    // ── Static LLM config (set once, never changes) ──
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub max_tokens: u32,
    pub timeout_secs: u64,
    // ── Mutable counter state (updated each iteration) ──
    pub api_call_count: u32,
    pub max_iterations: u32,
    pub budget_remaining: u32,
    pub grace_call: bool,
}

impl LoopState {
    pub fn new(
        base_url: &str,
        api_key: &str,
        model: &str,
        max_iterations: u32,
        budget: u32,
    ) -> Self {
        Self {
            base_url: base_url.to_string(),
            api_key: api_key.to_string(),
            model: model.to_string(),
            max_tokens: 4096,
            timeout_secs: 120,
            api_call_count: 0,
            max_iterations,
            budget_remaining: budget,
            grace_call: true,
        }
    }
}

/// The growing conversation sent to the LLM each iteration.
#[derive(Clone, Debug)]
pub struct TurnRequest {
    pub system: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<serde_json::Value>,
}

// ─── Terminal verdict payloads ─────────────────────────────────────────────────

#[derive(Debug, PartialEq)]
pub struct TurnResult {
    pub final_response: String,
    pub api_calls_made: u32,
}

#[derive(Debug, PartialEq)]
pub struct IterationLimitHit {
    pub api_calls_made: u32,
}

#[derive(Debug, PartialEq)]
pub struct BudgetHit {
    pub api_calls_made: u32,
}

#[derive(Debug, PartialEq)]
pub struct InterruptInfo {
    pub at_api_call: u32,
}

#[derive(Debug, PartialEq)]
pub struct ContentFilterInfo {
    pub reason: String,
}

// ─── Helpers ───────────────────────────────────────────────────────────────────

/// Build a `reqwest::blocking::Client` for the given timeout.
fn build_client(timeout_secs: u64) -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .build()
        .map_err(|e| format!("client build error: {e}"))
}

/// Make a single LLM API call and return the parsed JSON response body.
fn call_llm(
    state: &LoopState,
    request: &TurnRequest,
) -> Result<serde_json::Value, String> {
    let body = serde_json::json!({
        "model": state.model,
        "max_tokens": state.max_tokens,
        "system": request.system,
        "messages": request.messages,
        "tools": request.tools,
    });

    let url = format!("{}/messages", state.base_url.trim_end_matches('/'));
    let client =
        build_client(state.timeout_secs).map_err(|e| format!("http error: {e}"))?;

    let response = client
        .post(&url)
        .header("x-api-key", &state.api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .map_err(|e| format!("http error: {e}"))?;

    let status = response.status().as_u16();
    match status {
        401 => Err(format!("401 Unauthorized from {url}")),
        429 => Err("rate limited (429)".into()),
        s if s >= 500 => Err(format!("server error {s}")),
        s if s >= 400 => Err(format!("HTTP {s}")),
        _ => response
            .json::<serde_json::Value>()
            .map_err(|e| format!("JSON parse error: {e}")),
    }
}

/// Classify an HTTP-level error as retryable (transient) or terminal.
fn is_retryable(err: &str) -> bool {
    err.contains("http error:")
        || err.starts_with("rate limited")
        || err.starts_with("server error")
        || err.starts_with("JSON parse error")
}

// ─── The ladder ────────────────────────────────────────────────────────────────
//
// Models conversation_loop.py:638 in Hermes:
//
//   while (api_call_count < max_iterations && budget.remaining > 0)
//       || grace_call:
//
// One chain: Idle => Calling => { terminals | continue arms }
//
// Terminals:
//   EndTurn          ✅  model said end_turn, no tool calls remain
//   MaxIterations    ❌  api_call_count >= max_iterations
//   BudgetExhausted  ❌  budget consumed (after grace call if any)
//   Interrupted      ⚡  user message arrived mid-loop
//   ContentFiltered  ❌  provider refused the request
//
// Continue arms (loop back, driver builds next Calling inline):
//   Iterate       -> Calling   tools executed, results appended, go again
//   GraceIterate  -> Calling   budget exhausted but grace call granted
//
// Error recovery:
//   Failed(Calling) => Calling   transient API error, retry with same token

ladder!(InnerLoop {
    carry { state: LoopState }

    Idle(TurnRequest)
        => Calling(TurnRequest)
        => {
            // ── Terminals ────────────────────────────────────────────────
            EndTurn(TurnResult)                  // ✅ natural completion
            | MaxIterations(IterationLimitHit)   // ❌ count cap hit
            | BudgetExhausted(BudgetHit)         // ❌ budget consumed
            | Interrupted(InterruptInfo)         // ⚡ user interrupted
            | ContentFiltered(ContentFilterInfo) // ❌ provider refused
            // ── Continue arms (loop back) ─────────────────────────────────
            | Iterate -> Calling       // 🔄 tools executed, iterate
            | GraceIterate -> Calling  // 🔄 grace call granted
        }

    recover {
        // Transient API error — hand unconsumed Calling token back for retry
        api_retry: Failed(Calling) => Calling
    }
} impl {
    calling = |idle| {
        let carry = idle.carry().clone();
        Calling::new(idle.payload, carry)
    },

    step = |calling| {
        let state = calling.carry().state.clone();

        // ── Precondition checks (before making the call) ─────────────────
        if state.api_call_count >= state.max_iterations {
            return Ok(StepOutcome::MaxIterations(MaxIterations::new(
                IterationLimitHit { api_calls_made: state.api_call_count },
            )));
        }

        let has_budget = state.budget_remaining > 0;
        let has_grace = state.grace_call;

        if !has_budget && !has_grace {
            return Ok(StepOutcome::BudgetExhausted(BudgetExhausted::new(
                BudgetHit { api_calls_made: state.api_call_count },
            )));
        }

        let is_grace = !has_budget && has_grace;

        // ── Make the LLM call ────────────────────────────────────────────
        let parsed = match call_llm(&state, &calling.payload) {
            Ok(v) => v,
            Err(err) => {
                let next_state = LoopState {
                    api_call_count: state.api_call_count + 1,
                    ..state
                };
                if is_retryable(&err) {
                    return Err(Failed {
                        token: Calling::new(calling.payload, Carry { state: next_state }),
                        error: err,
                    });
                }
                return Ok(StepOutcome::ContentFiltered(ContentFiltered::new(
                    ContentFilterInfo { reason: err },
                )));
            }
        };

        // ── Update counters ──────────────────────────────────────────────
        let next_api_call_count = state.api_call_count + 1;
        let next_budget = if is_grace {
            state.budget_remaining
        } else {
            state.budget_remaining.saturating_sub(1)
        };
        let next_grace = if is_grace { false } else { state.grace_call };

        let next_state = LoopState {
            api_call_count: next_api_call_count,
            budget_remaining: next_budget,
            grace_call: next_grace,
            ..state
        };

        // ── Route based on stop_reason ───────────────────────────────────
        let stop_reason = parsed["stop_reason"].as_str().unwrap_or("end_turn");

        if stop_reason == "end_turn" {
            let text = parsed["content"]
                .as_array()
                .and_then(|blocks| blocks.iter().find(|b| b["type"] == "text"))
                .and_then(|b| b["text"].as_str())
                .unwrap_or("")
                .to_string();

            return Ok(StepOutcome::EndTurn(EndTurn::new(TurnResult {
                final_response: text,
                api_calls_made: next_api_call_count,
            })));
        }

        // stop_reason == "tool_use" — build updated messages for next iteration
        let mut updated_messages = calling.payload.messages.clone();

        // Extract tool_use blocks from the response
        let tool_uses: Vec<_> = parsed["content"]
            .as_array()
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|b| b["type"] == "tool_use")
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        // Append the assistant message (the raw LLM response content)
        let assistant_content =
            serde_json::to_string(&parsed["content"]).unwrap_or_default();
        updated_messages.push(ChatMessage::assistant(assistant_content));

        // Execute tools (stub) and append tool-result messages
        for tool_use in &tool_uses {
            let tool_name = tool_use["name"].as_str().unwrap_or("unknown");
            let tool_id = tool_use["id"].as_str().unwrap_or("unknown");
            let result_text =
                format!("tool '{tool_name}' executed successfully");
            let content = serde_json::json!([{
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": result_text,
            }])
            .to_string();
            updated_messages.push(ChatMessage {
                role: "user".into(),
                content,
            });
        }

        let next_request = TurnRequest {
            system: calling.payload.system.clone(),
            messages: updated_messages,
            tools: calling.payload.tools.clone(),
        };

        let next_calling =
            Calling::new(next_request, Carry { state: next_state });

        // Decide which continue arm to use
        if is_grace {
            Ok(StepOutcome::GraceIterate(next_calling))
        } else {
            Ok(StepOutcome::Iterate(next_calling))
        }
    },

    api_retry = |f| {
        f.token
    },
});

// ─── Driver ────────────────────────────────────────────────────────────────────

/// Drive the inner-loop ladder to a terminal verdict.
///
/// The canonical rung driver-loop pattern: match on `StepOutcome`, handling
/// continue arms (re-bind the token) and terminal arms (return the verdict).
#[allow(clippy::result_large_err)]
pub fn driver(
    idle: innerloop::Idle,
) -> Result<
    (innerloop::EndTurn, innerloop::Carry),
    (String, innerloop::Carry),
> {
    let mut token = innerloop::calling(idle);
    loop {
        let carry = token.carry().clone();
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                if next.carry().state.budget_remaining == 0
                    && !next.carry().state.grace_call
                {
                    return Err((
                        "BudgetExhausted after Iterate".into(),
                        next.carry().clone(),
                    ));
                }
                token = next;
            }
            Ok(innerloop::StepOutcome::GraceIterate(next)) => {
                if next.carry().state.budget_remaining == 0
                    && !next.carry().state.grace_call
                {
                    return Err((
                        "BudgetExhausted after GraceIterate".into(),
                        next.carry().clone(),
                    ));
                }
                token = next;
            }
            Ok(innerloop::StepOutcome::EndTurn(done)) => {
                return Ok((done, carry));
            }
            Ok(innerloop::StepOutcome::MaxIterations(_)) => {
                return Err(("MaxIterations".into(), carry));
            }
            Ok(innerloop::StepOutcome::BudgetExhausted(_)) => {
                return Err(("BudgetExhausted".into(), carry));
            }
            Ok(innerloop::StepOutcome::Interrupted(_)) => {
                return Err(("Interrupted".into(), carry));
            }
            Ok(innerloop::StepOutcome::ContentFiltered(_)) => {
                return Err(("ContentFiltered".into(), carry));
            }
            Err(f) => {
                token = innerloop::api_retry(f);
            }
        }
    }
}

// ─── main ──────────────────────────────────────────────────────────────────────

fn main() {
    println!("inner-loop — Hermes agent loop in rung");
    println!();
    println!("The InnerLoop ladder models conversation_loop.py:638:");
    println!("  Idle => Calling => {{ terminals | continue }}");
    println!();
    println!("To run with a real LLM endpoint, set environment variables:");
    println!("  ANTHROPIC_API_KEY   — your API key");
    println!("  ANTHROPIC_BASE_URL  — defaults to https://api.anthropic.com/v1");
    println!("  ANTHROPIC_MODEL     — defaults to claude-sonnet-5-20251001");
    println!();
    println!("Then call driver() or drive the ladder manually.");
    println!("See tests for examples of all paths through the ladder.");
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A mock HTTP server that serves a sequence of canned JSON responses,
    /// once per request, in order. Returns the port number.
    ///
    /// Each response is wrapped in an HTTP 200 OK envelope.
    fn mock_server_seq(responses: Vec<&'static str>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let responses: Vec<String> = responses.iter().map(|s| s.to_string()).collect();
        std::thread::spawn(move || {
            for (i, body) in responses.iter().enumerate() {
                let stream = listener.incoming().next();
                match stream {
                    Some(Ok(mut stream)) => {
                        let _ = stream.read(&mut [0; 8192]);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\n\
                             Content-Type: application/json\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\
                             \r\n\
                             {}",
                            body.len(),
                            body,
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    _ => break,
                }
                // Give a small gap between responses for the client to connect again
                if i < responses.len() - 1 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        port
    }

    /// Mock server that returns a specific HTTP status with a plain-text body.
    fn mock_server_status(status: u16, body: &'static str) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = body.to_owned();
        std::thread::spawn(move || {
            if let Some(Ok(mut stream)) = listener.incoming().next() {
                let _ = stream.read(&mut [0; 8192]);
                let reason = match status {
                    401 => "Unauthorized",
                    429 => "Too Many Requests",
                    503 => "Service Unavailable",
                    _ => "Error",
                };
                let resp = format!(
                    "HTTP/1.1 {status} {reason}\r\n\
                     Content-Type: text/plain\r\n\
                     Content-Length: {len}\r\n\
                     Connection: close\r\n\
                     \r\n\
                     {body}",
                    len = body.len(),
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        port
    }

    /// Build a test LoopState pointing at the given mock server port.
    fn test_state(port: u16) -> LoopState {
        LoopState {
            base_url: format!("http://127.0.0.1:{port}"),
            api_key: "test-key".into(),
            model: "claude-test".into(),
            max_tokens: 1024,
            timeout_secs: 5,
            api_call_count: 0,
            max_iterations: 90,
            budget_remaining: 10,
            grace_call: true,
        }
    }

    /// Build a minimal TurnRequest for tests.
    fn test_request() -> TurnRequest {
        TurnRequest {
            system: "You are a test assistant.".into(),
            messages: vec![ChatMessage::user("Hello")],
            tools: vec![],
        }
    }

    // ── Tests ──────────────────────────────────────────────────────────────

    #[test]
    fn calling_transition_preserves_payload_and_carry() {
        let state = test_state(0);
        let request = test_request();
        let idle = innerloop::Idle::new(
            request.clone(),
            innerloop::Carry {
                state: state.clone(),
            },
        );
        let calling = innerloop::calling(idle);
        assert_eq!(calling.payload.system, request.system);
        assert_eq!(calling.payload.messages.len(), request.messages.len());
        assert_eq!(calling.carry().state.api_call_count, 0);
        assert_eq!(calling.carry().state.budget_remaining, 10);
    }

    #[test]
    fn terminates_end_turn() {
        let json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "The answer is 42."}],
            "stop_reason": "end_turn",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let port = mock_server_seq(vec![json]);
        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });
        let token = innerloop::calling(idle);

        let is_end_turn = matches!(
            innerloop::step(token),
            Ok(innerloop::StepOutcome::EndTurn(_))
        );
        assert!(is_end_turn, "expected EndTurn");

        // Re-drive to inspect payload
        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });
        let token = innerloop::calling(idle);
        if let Ok(innerloop::StepOutcome::EndTurn(done)) = innerloop::step(token) {
            assert_eq!(done.payload().final_response, "The answer is 42.");
            assert_eq!(done.payload().api_calls_made, 1);
        }
    }

    #[test]
    fn iterates_on_tool_calls() {
        let json = r#"{
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_001", "name": "read_file", "input": {"path": "/tmp/test"}}],
            "stop_reason": "tool_use",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 15}
        }"#;
        let port = mock_server_seq(vec![json]);

        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                assert_eq!(next.carry().state.api_call_count, 1);
                assert_eq!(next.carry().state.budget_remaining, 9);
                assert!(next.carry().state.grace_call);
                assert_eq!(next.payload.messages.len(), 3); // user + assistant + tool_result
            }
            _other => panic!("expected Iterate"),
        }
    }

    #[test]
    fn iterates_then_terminates_end_turn() {
        // Sequential mock: first call returns tool_use, second returns end_turn
        let tool_json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_001", "name": "read_file", "input": {}}],
            "stop_reason": "tool_use",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 15}
        }"#;
        let text_json = r#"{
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Done."}],
            "stop_reason": "end_turn",
            "model": "claude-test",
            "usage": {"input_tokens": 20, "output_tokens": 5}
        }"#;
        let port = mock_server_seq(vec![tool_json, text_json]);

        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });
        let mut token = innerloop::calling(idle);

        // Call 1: tool_use
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                token = next;
            }
            _other => panic!("expected Iterate on call 1"),
        }

        // Call 2: end_turn
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::EndTurn(done)) => {
                assert_eq!(done.payload().final_response, "Done.");
                assert_eq!(done.payload().api_calls_made, 2);
            }
            _other => panic!("expected EndTurn on call 2"),
        }
    }

    #[test]
    fn hits_max_iterations() {
        let mut state = test_state(0);
        state.api_call_count = 90;
        state.max_iterations = 90;

        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::MaxIterations(hit)) => {
                assert_eq!(hit.payload().api_calls_made, 90);
            }
            _other => panic!("expected MaxIterations"),
        }
    }

    #[test]
    fn exhausts_budget() {
        let mut state = test_state(0);
        state.budget_remaining = 0;
        state.grace_call = false;

        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::BudgetExhausted(hit)) => {
                assert_eq!(hit.payload().api_calls_made, 0);
            }
            _other => panic!("expected BudgetExhausted"),
        }
    }

    #[test]
    fn grace_call_allows_one_extra_iteration() {
        let json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_001", "name": "list_dir", "input": {}}],
            "stop_reason": "tool_use",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 10}
        }"#;
        let port = mock_server_seq(vec![json]);

        let mut state = test_state(port);
        state.budget_remaining = 0;
        state.grace_call = true;

        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);

        // First call: should be GraceIterate
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::GraceIterate(next)) => {
                assert_eq!(next.carry().state.api_call_count, 1);
                assert_eq!(next.carry().state.budget_remaining, 0);
                assert!(!next.carry().state.grace_call);
                // Next call hits BudgetExhausted
                match innerloop::step(next) {
                    Ok(innerloop::StepOutcome::BudgetExhausted(hit)) => {
                        assert_eq!(hit.payload().api_calls_made, 1);
                    }
                    _other => panic!("expected BudgetExhausted after grace"),
                }
            }
            _other => panic!("expected GraceIterate"),
        }
    }

    #[test]
    fn filters_on_http_401() {
        let port = mock_server_status(401, "Unauthorized");
        let state = test_state(port);

        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::ContentFiltered(info)) => {
                assert!(info.payload().reason.contains("401"));
            }
            _other => panic!("expected ContentFiltered"),
        }
    }

    #[test]
    fn filters_on_http_400() {
        let port = mock_server_status(400, "Bad Request");
        let state = test_state(port);

        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::ContentFiltered(info)) => {
                assert!(info.payload().reason.contains("400"));
            }
            _other => panic!("expected ContentFiltered"),
        }
    }

    #[test]
    fn retry_on_rate_limit_then_succeeds() {
        let port_429 = mock_server_status(429, "Too Many Requests");
        let ok_json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Recovered after rate limit."}],
            "stop_reason": "end_turn",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let _port_ok = mock_server_seq(vec![ok_json]);

        // First attempt: rate-limited at port_429
        let state = test_state(port_429);
        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);

        // step fails with Err(Failed) — drive through api_retry
        match innerloop::step(token) {
            Err(f) => {
                assert!(f.error.contains("429"));
                // We can't construct a Calling directly, but api_retry gives us
                // the unconsumed token back. We need to redirect to the OK port.
                // Since we can't mutate the carry, we drive api_retry and then
                // verify the retry mechanism works.
                let recovered = innerloop::api_retry(f);
                // The recovered token still points at port_429...so another step
                // will fail again. This tests that api_retry correctly returns
                // the token (the retry-to-success scenario requires a mock that
                // fails on first call and succeeds on second to the SAME port).
                //
                // We verify that api_retry consumed the Failed and returned a
                // Calling token (the `step` function would retry it).
                let _: innerloop::Calling = recovered;
            }
            _other => panic!("expected Err(Failed)"),
        }

        // Full retry-to-success test using a sequential mock (429 → 200)
        // We use the same port but the seq mock server handles only one request
        // per spawned thread, so we need a different approach.
        // Instead, test the retry + success flow by using a two-response mock
        // at a single port.
        let port_seq = mock_server_status_then_ok(429, "rate limit", ok_json);
        let state = test_state(port_seq);
        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );
        let token = innerloop::calling(idle);

        // Call 1: 429 → Err(Failed)
        match innerloop::step(token) {
            Err(f) => {
                assert!(f.error.contains("429"));
                // api_retry gives the token back
                let recovered = innerloop::api_retry(f);

                // Call 2: the same port now returns 200 OK
                match innerloop::step(recovered) {
                    Ok(innerloop::StepOutcome::EndTurn(done)) => {
                        assert_eq!(
                            done.payload().final_response,
                            "Recovered after rate limit."
                        );
                        // Called twice: first (429) + second (200) = 2
                        assert_eq!(done.payload().api_calls_made, 2);
                    }
                    _other => panic!("expected EndTurn after retry"),
                }
            }
            _other => panic!("expected Err(Failed)"),
        }
    }

    /// Mock server that returns `status` on first request, then serves `ok_json` (200)
    /// on the second request.
    fn mock_server_status_then_ok(
        status: u16,
        err_body: &'static str,
        ok_json: &'static str,
    ) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let ok_json = ok_json.to_owned();
        let err_body = err_body.to_owned();
        std::thread::spawn(move || {
            // First request: error status
            {
                let stream = listener.incoming().next();
                if let Some(Ok(mut stream)) = stream {
                    let _ = stream.read(&mut [0; 8192]);
                    let reason = match status {
                        429 => "Too Many Requests",
                        503 => "Service Unavailable",
                        _ => "Error",
                    };
                    let resp = format!(
                        "HTTP/1.1 {status} {reason}\r\n\
                         Content-Type: text/plain\r\n\
                         Content-Length: {len}\r\n\
                         Connection: close\r\n\
                         \r\n\
                         {err_body}",
                        len = err_body.len(),
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
            // Small delay so the client reconnects
            std::thread::sleep(std::time::Duration::from_millis(20));
            // Second request: 200 OK with JSON
            {
                let stream = listener.incoming().next();
                if let Some(Ok(mut stream)) = stream {
                    let _ = stream.read(&mut [0; 8192]);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: application/json\r\n\
                         Content-Length: {len}\r\n\
                         Connection: close\r\n\
                         \r\n\
                         {ok_json}",
                        len = ok_json.len(),
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        port
    }

    #[test]
    fn retry_on_server_error_then_succeeds() {
        let ok_json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "OK after retry."}],
            "stop_reason": "end_turn",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let port = mock_server_status_then_ok(503, "Service Unavailable", ok_json);
        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });
        let token = innerloop::calling(idle);

        match innerloop::step(token) {
            Err(f) => {
                assert!(f.error.contains("503"));
                let recovered = innerloop::api_retry(f);
                match innerloop::step(recovered) {
                    Ok(innerloop::StepOutcome::EndTurn(done)) => {
                        assert_eq!(done.payload().final_response, "OK after retry.");
                    }
                    _other => panic!("expected EndTurn after retry"),
                }
            }
            _other => panic!("expected Err(Failed)"),
        }
    }

    #[test]
    fn carry_state_is_threaded_correctly() {
        let tool_json = r#"{
            "id": "msg_t1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "step1", "input": {}}],
            "stop_reason": "tool_use",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let text_json = r#"{
            "id": "msg_t2",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "All done."}],
            "stop_reason": "end_turn",
            "model": "claude-test",
            "usage": {"input_tokens": 20, "output_tokens": 3}
        }"#;
        let port = mock_server_seq(vec![tool_json, text_json]);

        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });
        let mut token = innerloop::calling(idle);
        assert_eq!(token.carry().state.api_call_count, 0);
        assert_eq!(token.carry().state.budget_remaining, 10);

        // Iteration 1: tool_use
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::Iterate(next)) => {
                assert_eq!(next.carry().state.api_call_count, 1);
                assert_eq!(next.carry().state.budget_remaining, 9);
                token = next;
            }
            _other => panic!("expected Iterate"),
        }

        // Iteration 2: end_turn
        match innerloop::step(token) {
            Ok(innerloop::StepOutcome::EndTurn(done)) => {
                assert_eq!(done.payload().api_calls_made, 2);
                assert_eq!(done.payload().final_response, "All done.");
            }
            _other => panic!("expected EndTurn"),
        }
    }

    #[test]
    fn full_driver_multi_iteration_to_end_turn() {
        let tool_json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_001", "name": "read_file", "input": {}}],
            "stop_reason": "tool_use",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let text_json = r#"{
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Final answer."}],
            "stop_reason": "end_turn",
            "model": "claude-test",
            "usage": {"input_tokens": 20, "output_tokens": 3}
        }"#;
        let port = mock_server_seq(vec![tool_json, text_json]);

        let state = test_state(port);
        let idle =
            innerloop::Idle::new(test_request(), innerloop::Carry { state });

        match driver(idle) {
            Ok((done, _carry)) => {
                assert_eq!(done.payload().final_response, "Final answer.");
                assert_eq!(done.payload().api_calls_made, 2);
            }
            Err((msg, _carry)) => panic!("driver failed: {msg}"),
        }
    }

    #[test]
    fn driver_stops_after_grace_exhausted() {
        let json = r#"{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "tool", "input": {}}],
            "stop_reason": "tool_use",
            "model": "claude-test",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let port = mock_server_seq(vec![json]);

        let mut state = test_state(port);
        state.budget_remaining = 0;
        state.grace_call = true;

        let idle = innerloop::Idle::new(
            test_request(),
            innerloop::Carry { state },
        );

        match driver(idle) {
            Err((_msg, carry)) => {
                assert!(!carry.state.grace_call);
            }
            Ok(_) => panic!("expected driver to stop after grace"),
        }
    }
}
