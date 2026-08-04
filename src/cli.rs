//! CLI definition for inner-loop.
//!
//! Two commands:
//! - `resolve` — find cheapest qualifying model via orq, persist to config
//! - `run` — execute the agent loop with the configured model

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "inner-loop",
    version,
    about = "Hermes agent loop on rung + rung-std",
    long_about = "A rung-ladder agent loop that delegates LLM calls to \
                  rung-std's LlmCall ladder. Uses orq for model selection."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand)]
pub enum Command {
    /// Find the cheapest model meeting requirements and persist to config.
    ///
    /// Reads the model catalog from the orq cache (run `orq fetch` first),
    /// finds the cheapest model satisfying all specified constraints, and
    /// writes the selection to `~/.config/inner-loop/config.yaml`.
    Resolve {
        /// Minimum context window in tokens.
        #[arg(long)]
        min_context: Option<i64>,

        /// Minimum reasoning level (low, medium, high, xhigh, max).
        #[arg(long)]
        min_reasoning: Option<String>,

        /// Only models supporting tool/function calling.
        #[arg(long)]
        requires_tools: bool,

        /// Only models supporting image/vision input.
        #[arg(long)]
        requires_vision: bool,

        /// Only models supporting structured outputs.
        #[arg(long)]
        requires_structured: bool,

        /// Maximum prompt price per million tokens (in dollars).
        #[arg(long)]
        max_price: Option<f64>,

        /// Restrict to a specific provider (e.g., "anthropic", "openai").
        #[arg(long)]
        provider: Option<String>,

        /// Prefer free models when available.
        #[arg(long)]
        prefer_free: bool,
    },

    /// Run the agent loop with the persisted model.
    ///
    /// Uses the model from `~/.config/inner-loop/config.yaml` unless
    /// RUNG_MODEL is explicitly set in the environment.
    Run {
        /// User prompt to send to the model (optional — defaults to a
        /// simple directory listing question).
        prompt: Option<String>,
    },
}
