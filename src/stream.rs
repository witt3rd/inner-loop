//! Streaming side-channel for CLI output.
//!
//! [`CliStreamer`] implements [`rung_std::StreamListener`] and prints streaming
//! events to stderr as they arrive: thinking in dim text, tool calls with
//! metadata, and response text inline — all while the ladder blocks on the
//! full response.
//!
//! Streaming is a read-only side channel (the verb — HTTP I/O — remains on
//! the arrow). The listener never drives a transition or touches the ladder.

use rung_std::llm::{ContentBlockDelta, ContentBlockStart, StreamEvent};
use std::io::Write;
use std::sync::Mutex;

/// Renders streaming LLM events to the terminal.
///
/// Text arrives incrementally and is printed inline (no buffering — each
/// `TextDelta` flushes). Thinking is printed in dim grey. Tool-use input
/// JSON accumulates across deltas and is prettified on block close.
pub struct CliStreamer {
    /// Call identifier for tracing (echoed in content-block starts).
    _call_id: String,
    /// Accumulated tool-use input JSON, keyed by block index.
    ///
    /// `Mutex` is required by the `Send + Sync` bound on `StreamListener`,
    /// though the listener is called from a single thread (the blocking
    /// HTTP response reader).
    tool_inputs: Mutex<Vec<(usize, String)>>,
}

impl CliStreamer {
    pub fn new(call_id: String) -> Self {
        Self {
            _call_id: call_id,
            tool_inputs: Mutex::new(Vec::new()),
        }
    }

    fn dim(s: &str) {
        eprint!("\x1b[2m{s}\x1b[0m");
        let _ = std::io::stderr().flush();
    }

    fn dim_ln(s: &str) {
        eprintln!("\x1b[2m{s}\x1b[0m");
    }

    fn highlight(s: &str) {
        eprint!("\x1b[1;36m{s}\x1b[0m"); // bold cyan
        let _ = std::io::stderr().flush();
    }

    fn get_input(&self, index: usize) -> String {
        let guard = self.tool_inputs.lock().unwrap();
        guard
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, s)| s.clone())
            .unwrap_or_default()
    }

    fn append_input(&self, index: usize, fragment: &str) {
        let mut guard = self.tool_inputs.lock().unwrap();
        if let Some((_, s)) = guard.iter_mut().find(|(i, _)| *i == index) {
            s.push_str(fragment);
        } else {
            guard.push((index, fragment.to_string()));
        }
    }
}

impl rung_std::llm::StreamListener for CliStreamer {
    fn on_event(&self, event: StreamEvent) {
        match event {
            StreamEvent::MessageStart { model, id } => {
                // Clear any leftover tool-input accumulators from a previous
                // message so stale JSON doesn't bleed into new blocks.
                self.tool_inputs.lock().unwrap().clear();
                eprintln!("\x1b[2m── stream start  {model}  {id}\x1b[0m");
            }

            StreamEvent::ContentBlockStart { index: _, block } => match block {
                ContentBlockStart::Text => {
                    eprint!("│ ");
                    let _ = std::io::stderr().flush();
                }
                ContentBlockStart::ToolUse { name, id } => {
                    eprintln!();
                    Self::highlight(&format!("│ 🔧 {name}"));
                    Self::dim_ln(&format!("│      id={id}"));
                    eprint!("│   ");
                    let _ = std::io::stderr().flush();
                }
                ContentBlockStart::Thinking => {
                    eprintln!();
                    Self::dim("│ 💭 ");
                }
            },

            StreamEvent::ContentBlockDelta { index, delta } => match delta {
                ContentBlockDelta::TextDelta(text) => {
                    eprint!("{text}");
                    let _ = std::io::stderr().flush();
                }
                ContentBlockDelta::ThinkingDelta(text) => {
                    Self::dim(&text);
                }
                ContentBlockDelta::InputJsonDelta(json) => {
                    self.append_input(index, &json);
                }
                ContentBlockDelta::SignatureDelta(_) => {
                    // Signature is an internal integrity field; not user-visible.
                }
            },

            StreamEvent::ContentBlockStop { index } => {
                // If we have accumulated tool input JSON for this block, print it.
                let input = self.get_input(index);
                if !input.is_empty() {
                    let pretty = serde_json::from_str::<serde_json::Value>(&input)
                        .map(|v| serde_json::to_string_pretty(&v).unwrap_or_else(|_| input.clone()))
                        .unwrap_or(input);
                    eprintln!();
                    Self::dim_ln(&format!("│   args: {pretty}"));
                }
                eprintln!();
            }

            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(sr) = stop_reason {
                    Self::dim_ln(&format!("── stop_reason: {sr:?}"));
                }
                if let Some(u) = usage {
                    Self::dim_ln(&format!(
                        "── usage: in={} out={} cache_read={} thinking={}",
                        u.input_tokens,
                        u.output_tokens,
                        u.cache_read_input_tokens,
                        u.thinking_tokens
                    ));
                }
            }

            StreamEvent::MessageStop => {
                Self::dim_ln("── stream end ──");
            }
        }
    }
}
