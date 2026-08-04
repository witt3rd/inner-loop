//! Configuration persistence for inner-loop — model selection resolved via
//! the orq crate, stored in `~/.config/inner-loop/config.yaml`.

use orq::resolve::RequirementsSpec;
use serde::{Deserialize, Serialize};

// ─── Config types ──────────────────────────────────────────────────────────────

/// A persisted model selection — the cheapest qualifying model from the last
/// `resolve` run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSelection {
    /// Full model ID (e.g., `"openai/gpt-4o-mini"`).
    pub id: String,
    /// Provider prefix derived from model_id (e.g., `"openai"`).
    pub provider: String,
    /// Prompt price per million tokens in dollars, if known.
    pub prompt_price_per_million: Option<f64>,
    /// Model's context length, if known.
    pub context_length: Option<i64>,
    /// Whether the model is free.
    pub is_free: bool,
    /// When the model was resolved.
    pub resolved_at: String,
}

/// The requirements that produced the current model selection.
/// Mirrors `orq::resolve::RequirementsSpec` but with YAML-friendly field names.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Requirements {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_context: Option<i64>,
    #[serde(default)]
    pub requires_structured: bool,
    #[serde(default)]
    pub requires_tools: bool,
    #[serde(default)]
    pub requires_vision: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_price_per_million: Option<f64>,
    #[serde(default)]
    pub prefer_free: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

/// The top-level config file — model + requirements + API key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnerLoopConfig {
    pub model: ModelSelection,
    pub requirements: Requirements,
    /// OpenRouter API key, pulled from Doppler on first resolve and persisted.
    /// Falls back to the RUNG_API_KEY env var at runtime.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openrouter_api_key: Option<String>,
}

// ─── Paths ─────────────────────────────────────────────────────────────────────

/// Returns the path to the inner-loop config directory.
pub fn config_dir() -> std::path::PathBuf {
    std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".config")
        .join("inner-loop")
}

/// Returns the path to the model config file.
pub fn config_path() -> std::path::PathBuf {
    config_dir().join("config.yaml")
}

// ─── Load / save ───────────────────────────────────────────────────────────────

/// Load the persisted model config, if it exists.
pub fn load_config() -> Option<InnerLoopConfig> {
    let path = config_path();
    if !path.exists() {
        return None;
    }
    let data = std::fs::read_to_string(&path).ok()?;
    serde_yaml::from_str(&data).ok()
}

/// Save the config to disk, creating the directory if needed.
pub fn save_config(cfg: &InnerLoopConfig) -> Result<(), String> {
    let dir = config_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create config dir: {e}"))?;
    let yaml = serde_yaml::to_string(cfg).map_err(|e| format!("serialization error: {e}"))?;
    std::fs::write(config_path(), yaml).map_err(|e| format!("write error: {e}"))?;
    Ok(())
}

// ─── API key from Doppler ──────────────────────────────────────────────────────

/// Try to read the OpenRouter API key from Doppler.
///
/// Runs `doppler secrets -p animus -c dev_personal get OPENROUTER_API_KEY --plain`.
/// Returns `None` if the command fails (Doppler not installed, not logged in,
/// or the key is absent).
fn read_openrouter_key_from_doppler() -> Option<String> {
    let output = std::process::Command::new("doppler")
        .args([
            "secrets",
            "-p",
            "animus",
            "-c",
            "dev_personal",
            "get",
            "OPENROUTER_API_KEY",
            "--plain",
        ])
        .output()
        .ok()?;
    if output.status.success() {
        let key = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if key.is_empty() { None } else { Some(key) }
    } else {
        None
    }
}

// ─── Resolution ────────────────────────────────────────────────────────────────

/// Resolve the cheapest qualifying model from the orq cache, persist to
/// config, and return the selection.
///
/// Returns an error if the cache is empty (run `orq fetch` first) or
/// no model matches the requirements.
pub fn resolve_and_save(requirements: RequirementsSpec) -> Result<ModelSelection, String> {
    let models = orq::cache::load_cache()
        .ok_or_else(|| "no cached models — run `orq fetch` first".to_string())?;

    let resolved = orq::resolve::resolve_best_model(&models, &requirements, None)
        .ok_or_else(|| "no model matches the given requirements".to_string())?;

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_else(|_| "0".into());

    let selection = ModelSelection {
        id: resolved.model_id.clone(),
        provider: resolved.provider.clone(),
        prompt_price_per_million: resolved.prompt_price_per_million,
        context_length: resolved.context_length,
        is_free: resolved.is_free,
        resolved_at: now,
    };

    let reqs = Requirements {
        min_reasoning: requirements.min_reasoning.clone(),
        min_context: requirements.min_context,
        requires_structured: requirements.requires_structured,
        requires_tools: requirements.requires_tools,
        requires_vision: requirements.requires_vision,
        max_price_per_million: requirements.max_price_per_million,
        prefer_free: requirements.prefer_free,
        provider: requirements.provider.clone(),
    };

    // Preserve any existing API key, or try Doppler.
    let api_key = load_config()
        .and_then(|c| c.openrouter_api_key)
        .or_else(read_openrouter_key_from_doppler);

    let cfg = InnerLoopConfig {
        model: selection.clone(),
        requirements: reqs,
        openrouter_api_key: api_key,
    };

    save_config(&cfg)?;

    Ok(selection)
}
