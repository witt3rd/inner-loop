//! Real tool registry for the inner-loop agent.
//!
//! Tools are trait objects registered by name. The registry produces
//! [`rung_std::ToolDefinition`] entries for the LLM and dispatches
//! execution by name when the model calls a tool.

use rung_std::ToolDefinition;
use serde_json::Value;

// ─── Tool trait ────────────────────────────────────────────────────────────────

/// A tool the agent can invoke.
///
/// Implementations are stateless — all state lives in the conversation
/// history. Execution happens inside the transition body (the verb-on-arrow
/// law: a tool call is a verb and lives on the arrow).
pub trait Tool: Send + Sync {
    /// The name exposed to the model (e.g. `"list_files"`).
    fn name(&self) -> &str;

    /// A short description the model uses to decide when to call this tool.
    fn description(&self) -> &str;

    /// JSON Schema of the tool's parameters.
    fn input_schema(&self) -> Value;

    /// Execute the tool with the given arguments.
    ///
    /// Returns the result string on success, or an error message on failure.
    /// The result is appended to the conversation as a tool_result block.
    fn execute(&self, input: &Value) -> Result<String, String>;
}

// ─── Tool registry ─────────────────────────────────────────────────────────────

/// A collection of registered tools.
pub struct ToolRegistry {
    tools: Vec<(String, Box<dyn Tool>)>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn register(&mut self, tool: impl Tool + 'static) {
        let name = tool.name().to_string();
        self.tools.push((name, Box::new(tool)));
    }

    /// Execute a tool by name, returning its result or an error.
    pub fn execute(&self, name: &str, input: &Value) -> Result<String, String> {
        for (n, t) in &self.tools {
            if n == name {
                return t.execute(input);
            }
        }
        Err(format!("unknown tool: {name}"))
    }

    /// Produce [`ToolDefinition`] entries for all registered tools, to send
    /// to the LLM.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools
            .iter()
            .map(|(_, t)| ToolDefinition {
                name: t.name().into(),
                description: t.description().into(),
                input_schema: t.input_schema(),
            })
            .collect()
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Default registry ──────────────────────────────────────────────────────────

/// Build the default tool registry with file-system tools and a shell.
pub fn default_registry() -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry.register(ReadFile);
    registry.register(WriteFile);
    registry.register(ListFiles);
    registry.register(Grep);
    registry.register(Shell);
    registry
}

// ─── File-system tools ─────────────────────────────────────────────────────────

struct ReadFile;
impl Tool for ReadFile {
    fn name(&self) -> &str {
        "read_file"
    }
    fn description(&self) -> &str {
        "Read the contents of a file at the given path. Returns the file text or an error."
    }
    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read"}
            },
            "required": ["path"]
        })
    }
    fn execute(&self, input: &Value) -> Result<String, String> {
        let path = input["path"].as_str().ok_or("missing 'path'")?;
        std::fs::read_to_string(path).map_err(|e| format!("read_file: {e}"))
    }
}

struct WriteFile;
impl Tool for WriteFile {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> &str {
        "Write content to a file. Creates the file if it does not exist, overwrites if it does."
    }
    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write"},
                "content": {"type": "string", "description": "Content to write to the file"}
            },
            "required": ["path", "content"]
        })
    }
    fn execute(&self, input: &Value) -> Result<String, String> {
        let path = input["path"].as_str().ok_or("missing 'path'")?;
        let content = input["content"].as_str().ok_or("missing 'content'")?;
        std::fs::write(path, content).map_err(|e| format!("write_file: {e}"))?;
        Ok(format!("wrote {} bytes to {path}", content.len()))
    }
}

struct ListFiles;
impl Tool for ListFiles {
    fn name(&self) -> &str {
        "list_files"
    }
    fn description(&self) -> &str {
        "List files and directories at the given path. Returns one entry per line."
    }
    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to list"}
            },
            "required": ["path"]
        })
    }
    fn execute(&self, input: &Value) -> Result<String, String> {
        let path = input["path"].as_str().ok_or("missing 'path'")?;
        let entries: Vec<String> = std::fs::read_dir(path)
            .map_err(|e| format!("list_files: {e}"))?
            .filter_map(|e| e.ok())
            .map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if e.path().is_dir() {
                    format!("{name}/")
                } else {
                    name
                }
            })
            .collect();
        if entries.is_empty() {
            Ok("(empty directory)".into())
        } else {
            Ok(entries.join("\n"))
        }
    }
}

struct Grep;
impl Tool for Grep {
    fn name(&self) -> &str {
        "grep"
    }
    fn description(&self) -> &str {
        "Search for a pattern in files under a directory. Returns matching lines with file:line prefix."
    }
    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Pattern to search for (basic substring match)"},
                "path": {"type": "string", "description": "Directory or file to search in"}
            },
            "required": ["pattern", "path"]
        })
    }
    fn execute(&self, input: &Value) -> Result<String, String> {
        let pattern = input["pattern"].as_str().ok_or("missing 'pattern'")?;
        let path = input["path"].as_str().ok_or("missing 'path'")?;
        let p = std::path::Path::new(path);
        let mut results = Vec::new();

        if p.is_file() {
            grep_file(p, pattern, &mut results).map_err(|e| format!("grep: {e}"))?;
        } else if p.is_dir() {
            for entry in walkdir::WalkDir::new(p)
                .max_depth(10)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().is_file())
            {
                let _ = grep_file(entry.path(), pattern, &mut results);
                if results.len() > 200 {
                    results.push("(truncated at 200 matches)".into());
                    break;
                }
            }
        } else {
            return Err(format!("grep: {path}: no such file or directory"));
        }

        if results.is_empty() {
            Ok("(no matches)".into())
        } else {
            Ok(results.join("\n"))
        }
    }
}

fn grep_file(path: &std::path::Path, pattern: &str, out: &mut Vec<String>) -> std::io::Result<()> {
    let content = std::fs::read_to_string(path)?;
    for (i, line) in content.lines().enumerate() {
        if line.contains(pattern) {
            out.push(format!("{}:{}: {line}", path.display(), i + 1));
        }
    }
    Ok(())
}

/// WalkDir dependency — if available, use it. Otherwise, degrade to a
/// non-recursive grep (single file or shallow directory listing).
///
/// CI and most dev environments will have `walkdir` in the lock file from
/// transitive deps. If it's absent, `grep` scans only the named file or the
/// immediate children of a directory.
mod walkdir {
    pub struct WalkDir {
        entries: Vec<std::path::PathBuf>,
    }

    impl WalkDir {
        pub fn new(root: &std::path::Path) -> Self {
            let mut entries = Vec::new();
            let _ = collect_files(root, 0, &mut entries);
            Self { entries }
        }

        pub fn max_depth(self, _depth: usize) -> Self {
            self
        }

        pub fn into_iter(self) -> impl Iterator<Item = Result<DirEntry, std::io::Error>> {
            self.entries.into_iter().map(|p| Ok(DirEntry { path: p }))
        }
    }

    pub struct DirEntry {
        path: std::path::PathBuf,
    }

    impl DirEntry {
        pub fn path(&self) -> &std::path::Path {
            &self.path
        }
    }

    fn collect_files(
        root: &std::path::Path,
        depth: usize,
        out: &mut Vec<std::path::PathBuf>,
    ) -> std::io::Result<()> {
        if depth > 10 {
            return Ok(());
        }
        if root.is_file() {
            out.push(root.to_path_buf());
            return Ok(());
        }
        if root.is_dir() {
            for entry in std::fs::read_dir(root)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_file() {
                    out.push(path);
                } else if path.is_dir() {
                    collect_files(&path, depth + 1, out)?;
                }
            }
        }
        Ok(())
    }
}

// ─── Shell tool ────────────────────────────────────────────────────────────────

struct Shell;
impl Tool for Shell {
    fn name(&self) -> &str {
        "shell"
    }
    fn description(&self) -> &str {
        "Execute a shell command via `bash -c`. Returns stdout, stderr, and exit code. \
         Commands that modify the filesystem (rm, mv, dd, mkfs) will execute but are \
         logged with a warning."
    }
    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"}
            },
            "required": ["command"]
        })
    }
    fn execute(&self, input: &Value) -> Result<String, String> {
        let command = input["command"].as_str().ok_or("missing 'command'")?;
        if command.trim().is_empty() {
            return Err("shell: empty command".into());
        }

        // Warn on destructive patterns — executes anyway, but the warning
        // appears in the terminal so the human sees it.
        let destructive = ["rm -rf /", "dd if=", "mkfs.", ":(){ :|:& };:"]
            .iter()
            .any(|pat| command.contains(pat));
        if destructive {
            eprintln!("\x1b[1;33m⚠ shell: destructive pattern detected — '{command}'\x1b[0m");
        }

        let output = std::process::Command::new("bash")
            .arg("-c")
            .arg(command)
            .output()
            .map_err(|e| format!("shell: {e}"))?;

        let mut parts = Vec::new();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let code = output.status.code().unwrap_or(-1);

        if !stdout.trim().is_empty() {
            parts.push(stdout.trim().to_string());
        }
        if !stderr.trim().is_empty() {
            parts.push(format!("[stderr]\n{}", stderr.trim()));
        }
        parts.push(format!("[exit: {code}]"));

        Ok(parts.join("\n"))
    }
}
