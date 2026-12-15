//! Sandboxed workspace tools (`list_dir`, `read_file`, `grep_search`, `repo_map`,
//! `search_history`, `read_turn`, `edit_file`, `write_file`, `run_command`) + pre-approval diff preview.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

static SAVED_FILTER_CHARS: AtomicUsize = AtomicUsize::new(0);

/// Approximate cumulative LLM prompt tokens saved in this process by `smart_tool_filter`.
pub fn tokens_saved_by_filter() -> usize {
    SAVED_FILTER_CHARS.load(Ordering::Relaxed) / 3
}

/// Strip ANSI CSI/OSC escape sequences and compress repetitive build/test progress boilerplate
/// (`Compiling ...`, `Downloading ...`, carriage-return spinners, passing `test ... ok` floods when a failure exists).
/// Preserves 100% of errors, warnings, failed test traces, and summary lines!
pub fn compress_command_output(raw: &str) -> String {
    // 1. Strip ANSI escape codes & resolve `\r` carriage-return overwrites per line
    let mut ansi_clean = String::with_capacity(raw.len());
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\x1b' {
            if i + 1 < chars.len() && chars[i + 1] == '[' {
                i += 2;
                while i < chars.len() && !('@'..='~').contains(&chars[i]) {
                    i += 1;
                }
                i += 1;
                continue;
            }
            if i + 1 < chars.len() && chars[i + 1] == ']' {
                i += 2;
                while i < chars.len() && chars[i] != '\x07' {
                    i += 1;
                }
                i += 1;
                continue;
            }
            i += 1;
            continue;
        }
        ansi_clean.push(ch);
        i += 1;
    }

    let has_test_failure = ansi_clean.contains("FAILED")
        || ansi_clean.contains("failures:")
        || ansi_clean.contains("panicked at");

    let mut out_lines: Vec<String> = Vec::new();
    let mut omitted_progress = 0usize;
    let mut omitted_ok_tests = 0usize;
    let mut prev_blank = false;

    for raw_ln in ansi_clean.split('\n') {
        // Handle `\r` progress-bar overwrites (keep final segment after last non-trailing `\r`)
        let ln = raw_ln
            .trim_end_matches('\r')
            .rsplit('\r')
            .next()
            .unwrap_or(raw_ln);
        let trimmed = ln.trim();
        if trimmed.is_empty() {
            if !prev_blank {
                out_lines.push(String::new());
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        let is_build_progress = trimmed.starts_with("Compiling ")
            || trimmed.starts_with("Checking ")
            || trimmed.starts_with("Downloading ")
            || trimmed.starts_with("Downloaded ")
            || trimmed.starts_with("Building [")
            || trimmed.starts_with("Fetch [")
            || trimmed.starts_with("Updating crates.io");
        if is_build_progress {
            omitted_progress += 1;
            continue;
        }
        if omitted_progress > 0 {
            out_lines.push(format!(
                "[... {omitted_progress} build/download progress line(s) omitted ...]"
            ));
            omitted_progress = 0;
        }

        if has_test_failure && trimmed.starts_with("test ") && trimmed.ends_with(" ... ok") {
            omitted_ok_tests += 1;
            continue;
        }
        if omitted_ok_tests > 0 {
            out_lines.push(format!(
                "[... {omitted_ok_tests} passing test line(s) omitted ...]"
            ));
            omitted_ok_tests = 0;
        }
        out_lines.push(ln.to_string());
    }
    if omitted_progress > 0 {
        out_lines.push(format!(
            "[... {omitted_progress} build/download progress line(s) omitted ...]"
        ));
    }
    if omitted_ok_tests > 0 {
        out_lines.push(format!(
            "[... {omitted_ok_tests} passing test line(s) omitted ...]"
        ));
    }

    let compressed = out_lines.join("\n");
    if raw.len() > compressed.len() {
        SAVED_FILTER_CHARS.fetch_add(raw.len() - compressed.len(), Ordering::Relaxed);
    }
    compressed
}
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Shared handle allowing `Esc` to immediately kill the active `run_command` process group.
#[derive(Debug, Default, Clone)]
pub struct ActiveCommandHandle {
    pid: Arc<AtomicU32>,
}

impl ActiveCommandHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&self, pid: u32) {
        self.pid.store(pid, Ordering::SeqCst);
    }

    pub fn get(&self) -> u32 {
        self.pid.load(Ordering::Relaxed)
    }

    pub fn clear(&self) {
        self.pid.store(0, Ordering::SeqCst);
    }

    pub fn abort(&self) {
        let p = self.pid.swap(0, Ordering::SeqCst);
        if p == 0 {
            return;
        }
        #[cfg(unix)]
        {
            const SIGKILL: i32 = 9;
            // SAFETY: `kill(-(p as i32), SIGKILL)` sends SIGKILL to the process group we spawned with `process_group(0)`.
            unsafe {
                kill(-(p as i32), SIGKILL);
            }
        }
    }
}

/// Read-only exploration & recall tool schemas available in BOTH `agent` and `plan` modes.
pub fn readonly_tool_schemas() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and directories under a relative path in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string", "description": "Relative directory path (default '.')" } }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file with optional 1-based start_line and end_line.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace text files for a substring pattern (with optional case_insensitive and file filter).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "path": { "type": "string" },
                        "case_insensitive": { "type": "boolean" },
                        "include": { "type": "string", "description": "Optional filename suffix or glob, e.g. '*.rs'" }
                    },
                    "required": ["query"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "repo_map",
                "description": "Get a structural overview of source files and top-level symbols (structs, traits, functions, classes) in the workspace or subdirectory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Optional relative directory (default '.')" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "glob_files",
                "description": "Recursively find workspace files matching a glob pattern (supports `*`, `**`, `?`, e.g. `**/*.rs`, `src/**/test_*.py`).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Glob pattern relative to `path` (e.g. `**/*.rs`, `*.toml`)" },
                        "path": { "type": "string", "description": "Optional starting subdirectory (default '.')" },
                        "max_results": { "type": "integer", "description": "Max files to return (default 200, max 500)" }
                    },
                    "required": ["pattern"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_image",
                "description": "Inspect an image file (PNG, JPEG, GIF, WebP, BMP) in the workspace, returning metadata and attaching it visually for multimodal models.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Workspace-relative path to the image file" }
                    },
                    "required": ["path"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch an HTTP(S) URL and extract clean readable text (HTML stripped).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "Full http:// or https:// URL" },
                        "timeout_secs": { "type": "integer", "description": "Optional timeout in seconds (5..60, default 20)" }
                    },
                    "required": ["url"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the public web and return top result titles, URLs, and snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query" },
                        "max_results": { "type": "integer", "description": "Max results (1..15, default 8)" }
                    },
                    "required": ["query"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "todo_read",
                "description": "Read the shared session task checklist (visible across main agent and subagents).",
                "parameters": { "type": "object", "properties": {} }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "todo_write",
                "description": "Create or update the shared session task checklist for tracking multi-step plans.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string" },
                                    "content": { "type": "string" },
                                    "status": { "type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"] },
                                    "owner": { "type": "string" }
                                },
                                "required": ["content"]
                            }
                        },
                        "merge": { "type": "boolean", "description": "If true, upsert tasks by `id`; if false (default), replace the entire list." }
                    },
                    "required": ["tasks"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "ask_user",
                "description": "Ask the user a structured clarification question (optionally with numbered choices) mid-turn and receive their answer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "Clear, concise question to ask the user" },
                        "options": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Optional numbered choices the user can pick from"
                        },
                        "allow_freeform": { "type": "boolean", "description": "Allow custom text reply in addition to choices (default true)" }
                    },
                    "required": ["question"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "search_history",
                "description": "Search full verbatim session history in SQLite (including shaken or compacted tool outputs).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" }
                    },
                    "required": ["query"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_turn",
                "description": "Read a specific verbatim turn from SQLite session history by numeric turn_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "turn_id": { "type": "integer" }
                    },
                    "required": ["turn_id"]
                }
            }
        }),
    ]
}

/// Full OpenAI `tools` JSON schema array advertised to the model in `agent` mode.
pub fn builtin_tool_schemas() -> Vec<serde_json::Value> {
    let mut tools = readonly_tool_schemas();
    tools.extend([
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace an exact target snippet in a workspace file (must match uniquely unless replace_all is true).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a workspace file with full content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "delete_file",
                "description": "Delete a file (or empty directory) inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "move_file",
                "description": "Move or rename a file or directory inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "from": { "type": "string", "description": "Source workspace-relative path" },
                        "to": { "type": "string", "description": "Destination workspace-relative path" }
                    },
                    "required": ["from", "to"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command inside the workspace (supports optional `cwd`, `timeout_secs` 1..600, and `background: true` for long-running/interactive processes).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "cwd": { "type": "string", "description": "Optional workspace-relative working directory" },
                        "timeout_secs": { "type": "integer", "description": "Optional timeout in seconds (1..600, default 60)" },
                        "background": { "type": "boolean", "description": "If true, start in background and return a `process_id` for `manage_process`" }
                    },
                    "required": ["command"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "manage_process",
                "description": "Inspect, read output from, send stdin to, or stop managed background processes started with `run_command(background=true)`.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "read", "write", "stop"] },
                        "process_id": { "type": "string", "description": "Process ID (e.g. `bg_1`), required for read/write/stop" },
                        "input": { "type": "string", "description": "Text to send to stdin (for action=`write`; include `\\n` if needed)" },
                        "wait_ms": { "type": "integer", "description": "Optional wait in ms before reading output (0..10000)" },
                        "from_start": { "type": "boolean", "description": "If true, read full buffered output instead of only unread bytes" }
                    },
                    "required": ["action"]
                }
            }
        }),
    ]);
    tools
}

/// Resolve `rel` safely inside `root`, blocking `..` escapes outside the workspace.
pub fn resolve_sandboxed(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let canon_root = root.canonicalize().map_err(|e| e.to_string())?;
    let candidate = if Path::new(rel).is_absolute() {
        PathBuf::from(rel)
    } else {
        canon_root.join(rel)
    };
    let resolved = if candidate.exists() {
        candidate.canonicalize().map_err(|e| e.to_string())?
    } else {
        // Normalize parent for new files
        let parent = candidate
            .parent()
            .ok_or_else(|| "invalid target path".to_string())?;
        let fname = candidate
            .file_name()
            .ok_or_else(|| "missing file name".to_string())?;
        let base = if parent.exists() {
            parent.canonicalize().map_err(|e| e.to_string())?
        } else {
            // Walk up until existing ancestor
            let mut cur = parent.to_path_buf();
            let mut tail = Vec::new();
            while !cur.exists() {
                if let Some(n) = cur.file_name() {
                    tail.push(n.to_os_string());
                }
                if !cur.pop() {
                    break;
                }
            }
            let mut c = cur.canonicalize().map_err(|e| e.to_string())?;
            for seg in tail.into_iter().rev() {
                c.push(seg);
            }
            c
        };
        base.join(fname)
    };
    if !resolved.starts_with(&canon_root) {
        return Err(format!("sandbox blocked path outside workspace: {rel}"));
    }
    Ok(resolved)
}

/// Build a compact unified diff preview (up to 24 lines) before executing `edit_file` or `write_file`.
pub fn preview_tool_diff(root: &Path, name: &str, args: &serde_json::Value) -> Option<String> {
    match name {
        "edit_file" => {
            let rel = args.get("path")?.as_str()?;
            let target = args.get("target")?.as_str()?;
            let repl = args.get("replacement")?.as_str()?;
            if target.is_empty() {
                return None;
            }
            let mut out = format!("--- a/{rel}\n+++ b/{rel}\n");
            for (lines_shown, ln) in target.lines().enumerate() {
                if lines_shown >= 12 {
                    out.push_str("- ... (truncated)\n");
                    break;
                }
                out.push_str(&format!("-{ln}\n"));
            }
            for (added_shown, ln) in repl.lines().enumerate() {
                if added_shown >= 12 {
                    out.push_str("+ ... (truncated)\n");
                    break;
                }
                out.push_str(&format!("+{ln}\n"));
            }
            Some(out)
        }
        "write_file" => {
            let rel = args.get("path")?.as_str()?;
            let content = args.get("content")?.as_str()?;
            let exists = resolve_sandboxed(root, rel)
                .ok()
                .is_some_and(|p| p.is_file());
            let mut out = if exists {
                format!("--- a/{rel} (overwrite)\n+++ b/{rel}\n")
            } else {
                format!(
                    "--- /dev/null\n+++ b/{rel} (new file, {} bytes)\n",
                    content.len()
                )
            };
            for (idx, ln) in content.lines().enumerate() {
                if idx >= 14 {
                    out.push_str(&format!(
                        "+ ... (+{} more lines)\n",
                        content.lines().count().saturating_sub(14)
                    ));
                    break;
                }
                out.push_str(&format!("+{ln}\n"));
            }
            Some(out)
        }
        "delete_file" => {
            let rel = args.get("path")?.as_str()?;
            Some(format!("--- a/{rel}\n+++ /dev/null (delete file)\n"))
        }
        "move_file" => {
            let from = args.get("from")?.as_str()?;
            let to = args.get("to")?.as_str()?;
            Some(format!("--- a/{from}\n+++ b/{to} (move/rename)\n"))
        }
        _ => None,
    }
}

/// Execute a built-in workspace tool with default caps (`max_chars=6000`, `smart_filter=false`).
#[cfg(test)]
pub fn execute_tool(
    root: &Path,
    name: &str,
    args: &serde_json::Value,
    active_cmd: Option<&ActiveCommandHandle>,
) -> Result<(String, String), String> {
    execute_tool_with_opts(root, name, args, active_cmd, 6000, false)
}

/// Execute a built-in workspace tool with configurable output budget & smart command boilerplate filtering.
pub fn execute_tool_with_opts(
    root: &Path,
    name: &str,
    args: &serde_json::Value,
    active_cmd: Option<&ActiveCommandHandle>,
    tool_max_chars: usize,
    smart_filter: bool,
) -> Result<(String, String), String> {
    let cap_chars = tool_max_chars.clamp(800, 32_000);
    match name {
        "list_dir" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let dir = resolve_sandboxed(root, rel)?;
            let mut entries = Vec::new();
            for e in fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with('.') && n != ".env.example" {
                    continue;
                }
                let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                entries.push(if is_dir { format!("{n}/") } else { n });
            }
            entries.sort();
            let count = entries.len();
            Ok((format!("{rel} ({count} entries)"), entries.join("\n")))
        }
        "read_file" => {
            const MAX_LINE_CHARS: usize = 400;
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing `path`")?;
            let path = resolve_sandboxed(root, rel)?;
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let lines: Vec<&str> = raw.lines().collect();
            let total = lines.len();
            let start = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .map(|v| (v as usize).saturating_sub(1))
                .unwrap_or(0)
                .min(total);
            let end = args
                .get("end_line")
                .and_then(|v| v.as_u64())
                .map(|v| (v as usize).min(total))
                .unwrap_or((start + 250).min(total));
            let mut out = format!("[file:{rel} L{}-L{}/{total}]\n", start + 1, end);
            let mut actual_end = start;
            let mut truncated = false;
            for (i, line) in lines[start..end].iter().enumerate() {
                let clipped: String = if line.chars().count() > MAX_LINE_CHARS {
                    let head: String = line.chars().take(MAX_LINE_CHARS).collect();
                    format!("{head}…[line truncated]")
                } else {
                    (*line).to_string()
                };
                let entry = format!("{:>4}: {clipped}\n", start + i + 1);
                if out.len() + entry.len() > cap_chars && i > 0 {
                    truncated = true;
                    break;
                }
                out.push_str(&entry);
                actual_end = start + i + 1;
            }
            if truncated && actual_end < total {
                out.push_str(&format!(
                    "...[output capped at {cap_chars} chars; call read_file(path=\"{rel}\", start_line={}) for more]\n",
                    actual_end + 1
                ));
            }
            Ok((format!("{rel} (L{}-L{actual_end}/{total})", start + 1), out))
        }
        "grep_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or("missing `query`")?;
            if query.is_empty() {
                return Err("`query` cannot be empty".into());
            }
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let case_insensitive = args
                .get("case_insensitive")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let include_filter = args
                .get("include")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().trim_start_matches('*').to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            let target = resolve_sandboxed(root, rel)?;
            let mut hits = Vec::new();
            let needle = if case_insensitive {
                query.to_ascii_lowercase()
            } else {
                query.to_string()
            };
            grep_walk(
                &target,
                root,
                &needle,
                case_insensitive,
                include_filter.as_deref(),
                &mut hits,
                80,
            );
            let summary = format!("'{query}' ({} match(es))", hits.len());
            let mut joined = hits.join("\n");
            if joined.chars().count() > cap_chars {
                joined = joined.chars().take(cap_chars).collect();
                joined.push_str(&format!("\n...[grep output capped at {cap_chars} chars]"));
            }
            Ok((summary, joined))
        }
        "repo_map" => {
            let rel = args.get("path").and_then(|v| v.as_str());
            let map = super::workspace::build_repo_map(root, rel, cap_chars)?;
            let line_cnt = map.lines().count();
            let label = rel.unwrap_or(".");
            Ok((format!("{label} ({line_cnt} lines)"), map))
        }
        "edit_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing `path`")?;
            let target = args
                .get("target")
                .and_then(|v| v.as_str())
                .ok_or("missing `target`")?;
            let repl = args
                .get("replacement")
                .and_then(|v| v.as_str())
                .ok_or("missing `replacement`")?;
            let replace_all = args
                .get("replace_all")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if target.is_empty() {
                return Err("`target` snippet cannot be empty".into());
            }
            let path = resolve_sandboxed(root, rel)?;
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;

            // Support CRLF files transparently when the model sends LF `\n` snippets
            let (eff_target, eff_repl) = if raw.contains(target) {
                (target.to_string(), repl.to_string())
            } else if raw.contains("\r\n") && !target.contains("\r\n") {
                let crlf_t = target.replace('\n', "\r\n");
                if raw.contains(&crlf_t) {
                    let crlf_r = repl.replace("\r\n", "\n").replace('\n', "\r\n");
                    (crlf_t, crlf_r)
                } else {
                    return Err(format!("target snippet not found in {rel}"));
                }
            } else {
                return Err(format!("target snippet not found in {rel}"));
            };

            let matches = raw.matches(&eff_target).count();
            if matches > 1 && !replace_all {
                return Err(format!(
                    "target snippet matched {matches} locations in {rel}; include 2-3 surrounding lines for a unique match or pass `replace_all: true`"
                ));
            }
            let updated = if replace_all {
                raw.replace(&eff_target, &eff_repl)
            } else {
                raw.replacen(&eff_target, &eff_repl, 1)
            };
            fs::write(&path, &updated).map_err(|e| e.to_string())?;
            let old_lines = eff_target.lines().count().max(1);
            let new_lines = eff_repl.lines().count();
            let rep_cnt = if replace_all { matches } else { 1 };
            Ok((
                format!(
                    "edited {rel} (+{}/-{})",
                    new_lines * rep_cnt,
                    old_lines * rep_cnt
                ),
                format!(
                    "Successfully edited {rel} ({rep_cnt} replacement(s), +{} / -{} lines)",
                    new_lines * rep_cnt,
                    old_lines * rep_cnt
                ),
            ))
        }
        "write_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing `path`")?;
            let content = args
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or("missing `content`")?;
            let path = resolve_sandboxed(root, rel)?;
            if let Some(p) = path.parent() {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::write(&path, content).map_err(|e| e.to_string())?;
            Ok((
                format!("wrote {rel} ({} bytes)", content.len()),
                format!("Wrote {} bytes to {rel}", content.len()),
            ))
        }
        "glob_files" => {
            let pattern = args
                .get("pattern")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("missing `pattern`")?;
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let base = resolve_sandboxed(root, rel)?;
            let max_results = args
                .get("max_results")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).clamp(1, 500))
                .unwrap_or(200);
            let mut hits = Vec::new();
            glob_walk(&base, &base, root, pattern, &mut hits, max_results);
            hits.sort();
            let count = hits.len();
            let summary = format!("{count} match(es)");
            let body = if hits.is_empty() {
                format!("No files matched `{pattern}` under `{rel}`.")
            } else {
                let mut out = hits.join("\n");
                if count >= max_results {
                    out.push_str(&format!("\n...[capped at {max_results} matches]"));
                }
                out
            };
            Ok((summary, body))
        }
        "read_image" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing `path`")?;
            let (summary, report, _) = load_workspace_image(root, rel)?;
            Ok((summary, report))
        }
        "delete_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing `path`")?;
            let path = resolve_sandboxed(root, rel)?;
            if path == root.canonicalize().unwrap_or_else(|_| root.to_path_buf()) {
                return Err("refusing to delete workspace root".into());
            }
            let meta =
                fs::symlink_metadata(&path).map_err(|e| format!("cannot delete {rel}: {e}"))?;
            if meta.is_dir() {
                fs::remove_dir(&path).map_err(|e| {
                    format!("failed to remove directory {rel} (must be empty): {e}")
                })?;
            } else {
                fs::remove_file(&path).map_err(|e| format!("failed to delete {rel}: {e}"))?;
            }
            Ok((format!("deleted {rel}"), format!("Deleted {rel}")))
        }
        "move_file" => {
            let from_rel = args
                .get("from")
                .and_then(|v| v.as_str())
                .ok_or("missing `from`")?;
            let to_rel = args
                .get("to")
                .and_then(|v| v.as_str())
                .ok_or("missing `to`")?;
            let from_path = resolve_sandboxed(root, from_rel)?;
            let to_path = resolve_sandboxed(root, to_rel)?;
            if !from_path.exists() {
                return Err(format!("source path does not exist: {from_rel}"));
            }
            if let Some(parent) = to_path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::rename(&from_path, &to_path)
                .map_err(|e| format!("failed moving {from_rel} -> {to_rel}: {e}"))?;
            Ok((
                format!("moved {from_rel} -> {to_rel}"),
                format!("Moved {from_rel} -> {to_rel}"),
            ))
        }
        "run_command" => {
            let cmd = args
                .get("command")
                .and_then(|v| v.as_str())
                .ok_or("missing `command`")?;
            let cwd_dir = match args
                .get("cwd")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(rel_cwd) => {
                    let resolved = resolve_sandboxed(root, rel_cwd)?;
                    if !resolved.is_dir() {
                        return Err(format!("cwd is not a directory: {rel_cwd}"));
                    }
                    resolved
                }
                None => root.to_path_buf(),
            };
            let timeout_secs = args
                .get("timeout_secs")
                .and_then(|v| v.as_u64())
                .unwrap_or(60)
                .clamp(1, 600);
            let mut command = Command::new("bash");
            command
                .args(["-lc", cmd])
                .current_dir(&cwd_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(unix)]
            command.process_group(0);

            let mut child = command.spawn().map_err(|e| e.to_string())?;
            let pid = child.id();
            if let Some(h) = active_cmd {
                h.set(pid);
            }
            const MAX_PIPE_CAPTURE: usize = 256 * 1024;
            let drain_bounded = |pipe: Option<std::process::ChildStdout>| -> Vec<u8> {
                let mut captured = Vec::new();
                if let Some(mut p) = pipe {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = p.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        if captured.len() < MAX_PIPE_CAPTURE {
                            let keep = (MAX_PIPE_CAPTURE - captured.len()).min(n);
                            captured.extend_from_slice(&buf[..keep]);
                        }
                    }
                }
                captured
            };
            let drain_bounded_err = |pipe: Option<std::process::ChildStderr>| -> Vec<u8> {
                let mut captured = Vec::new();
                if let Some(mut p) = pipe {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = p.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        if captured.len() < MAX_PIPE_CAPTURE {
                            let keep = (MAX_PIPE_CAPTURE - captured.len()).min(n);
                            captured.extend_from_slice(&buf[..keep]);
                        }
                    }
                }
                captured
            };
            let out_pipe = child.stdout.take();
            let err_pipe = child.stderr.take();
            let t_out = std::thread::spawn(move || drain_bounded(out_pipe));
            let t_err = std::thread::spawn(move || drain_bounded_err(err_pipe));

            let deadline = Instant::now() + Duration::from_secs(timeout_secs);
            let mut timed_out = false;
            let status = loop {
                if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
                    break st;
                }
                if Instant::now() >= deadline {
                    timed_out = true;
                    if let Some(h) = active_cmd {
                        h.abort();
                    } else {
                        let _ = child.kill();
                    }
                    break child.wait().map_err(|e| e.to_string())?;
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            if let Some(h) = active_cmd {
                h.clear();
            }
            let stdout_bytes = t_out.join().unwrap_or_default();
            let stderr_bytes = t_err.join().unwrap_or_default();
            if timed_out {
                return Err(format!(
                    "command timed out after {timeout_secs}s (process group terminated)"
                ));
            }
            let code = status.code().unwrap_or(-1);
            let mut combined = String::from_utf8_lossy(&stdout_bytes).to_string();
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            if !stderr.is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(&stderr);
            }
            if smart_filter {
                combined = compress_command_output(&combined);
            }
            let cmd_cap = cap_chars.max(1200);
            if combined.chars().count() > cmd_cap {
                combined = combined.chars().take(cmd_cap).collect();
                combined.push_str("\n...[truncated]");
            }
            Ok((
                format!("exit {code}"),
                format!("exit_code={code}\n{combined}"),
            ))
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

/// Load a workspace image (PNG/JPEG/GIF/WebP/BMP, max 8 MiB), extract dimensions if available,
/// and return `(summary, text_report, data_uri)` for multimodal vision inspection.
pub fn load_workspace_image(root: &Path, rel: &str) -> Result<(String, String, String), String> {
    let path = resolve_sandboxed(root, rel)?;
    let bytes = fs::read(&path).map_err(|e| format!("failed to read image {rel}: {e}"))?;
    const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
    if bytes.is_empty() {
        return Err(format!("image file is empty: {rel}"));
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "image {rel} is too large ({} bytes; max 8 MiB)",
            bytes.len()
        ));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mime =
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) || ext == "png" {
            "image/png"
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) || ext == "jpg" || ext == "jpeg" {
            "image/jpeg"
        } else if bytes.starts_with(b"GIF8") || ext == "gif" {
            "image/gif"
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
            || ext == "webp"
        {
            "image/webp"
        } else if bytes.starts_with(b"BM") || ext == "bmp" {
            "image/bmp"
        } else {
            return Err(format!(
                "unsupported image format for `{rel}` (supported: png, jpg, jpeg, gif, webp, bmp)"
            ));
        };

    let dims = probe_image_dimensions(&bytes, mime);
    let dim_str = dims
        .map(|(w, h)| format!("{w}x{h}"))
        .unwrap_or_else(|| "unknown".to_string());
    let b64 = base64_encode_bytes(&bytes);
    let data_uri = format!("data:{mime};base64,{b64}");
    let summary = format!("{rel} ({mime}, {dim_str}, {}B)", bytes.len());
    let report = format!(
        "[read_image:{rel} mime={mime} dimensions={dim_str} bytes={}]\nImage loaded and attached for visual inspection.",
        bytes.len()
    );
    Ok((summary, report, data_uri))
}

fn probe_image_dimensions(bytes: &[u8], mime: &str) -> Option<(u32, u32)> {
    if mime == "image/png" && bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return Some((w, h));
    }
    if mime == "image/gif" && bytes.len() >= 10 {
        let w = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
        let h = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
        return Some((w, h));
    }
    if mime == "image/bmp" && bytes.len() >= 26 {
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs();
        let h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs();
        return Some((w, h));
    }
    if mime == "image/jpeg" && bytes.len() > 4 {
        let mut i = 2usize;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            let marker = bytes[i + 1];
            i += 2;
            if marker == 0xD8 || marker == 0xD9 || marker == 0x01 || (0xD0..=0xD7).contains(&marker)
            {
                continue;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            if matches!(
                marker,
                0xC0 | 0xC1
                    | 0xC2
                    | 0xC3
                    | 0xC5
                    | 0xC6
                    | 0xC7
                    | 0xC9
                    | 0xCA
                    | 0xCB
                    | 0xCD
                    | 0xCE
                    | 0xCF
            ) && seg_len >= 7
            {
                let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                return Some((w, h));
            }
            i += seg_len;
        }
    }
    None
}

fn base64_encode_bytes(bytes: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn glob_walk(
    dir: &Path,
    base: &Path,
    workspace_root: &Path,
    pattern: &str,
    hits: &mut Vec<String>,
    max_hits: usize,
) {
    if hits.len() >= max_hits {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    let has_slash = pattern.contains('/');
    for entry in entries {
        if hits.len() >= max_hits {
            break;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            ".git" | "target" | "node_modules" | ".venv" | "__pycache__"
        ) {
            continue;
        }
        if path.is_dir() {
            glob_walk(&path, base, workspace_root, pattern, hits, max_hits);
        } else if path.is_file() {
            let rel_to_base = path
                .strip_prefix(base)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let matched = if has_slash {
                glob_match(pattern, &rel_to_base)
            } else {
                glob_match(pattern, &name) || glob_match(pattern, &rel_to_base)
            };
            if matched {
                let rel_ws = path
                    .strip_prefix(workspace_root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                hits.push(rel_ws);
            }
        }
    }
}

/// Recursive wildcard glob matcher supporting `*` (non-slash), `**` (any path segments), and `?`.
/// Memoized in O(pattern_len * text_len) to prevent catastrophic backtracking.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let cols = t.len() + 1;
    let mut memo: Vec<Option<bool>> = vec![None; (p.len() + 1) * cols];

    fn rec(
        p: &[char],
        t: &[char],
        pi: usize,
        ti: usize,
        cols: usize,
        memo: &mut [Option<bool>],
    ) -> bool {
        let key = pi * cols + ti;
        if let Some(cached) = memo[key] {
            return cached;
        }
        let ans = if pi == p.len() {
            ti == t.len()
        } else if p[pi] == '*' {
            if pi + 1 < p.len() && p[pi + 1] == '*' {
                if pi + 2 < p.len() && p[pi + 2] == '/' {
                    // `**/` matches zero directories OR one-or-more segments ending at `/`
                    let next_pi = pi + 3;
                    let mut matched = rec(p, t, next_pi, ti, cols, memo);
                    if !matched {
                        for k in (ti + 1)..=t.len() {
                            if t[k - 1] == '/' && rec(p, t, next_pi, k, cols, memo) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    matched
                } else {
                    // Bare `**` matches any sequence including `/`
                    let next_pi = pi + 2;
                    let mut matched = false;
                    for k in ti..=t.len() {
                        if rec(p, t, next_pi, k, cols, memo) {
                            matched = true;
                            break;
                        }
                    }
                    matched
                }
            } else {
                // Single `*` matches zero or more non-`/` characters
                let mut matched = false;
                for k in ti..=t.len() {
                    if k > ti && t[k - 1] == '/' {
                        break;
                    }
                    if rec(p, t, pi + 1, k, cols, memo) {
                        matched = true;
                        break;
                    }
                }
                matched
            }
        } else if p[pi] == '?' {
            ti < t.len() && t[ti] != '/' && rec(p, t, pi + 1, ti + 1, cols, memo)
        } else {
            ti < t.len() && p[pi] == t[ti] && rec(p, t, pi + 1, ti + 1, cols, memo)
        };
        memo[key] = Some(ans);
        ans
    }

    rec(&p, &t, 0, 0, cols, &mut memo)
}

fn grep_walk(
    dir: &Path,
    root: &Path,
    needle: &str,
    case_insensitive: bool,
    include_suffix: Option<&str>,
    hits: &mut Vec<String>,
    max_hits: usize,
) {
    if hits.len() >= max_hits {
        return;
    }
    if dir.is_file() {
        grep_file(
            dir,
            root,
            needle,
            case_insensitive,
            include_suffix,
            hits,
            max_hits,
        );
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        if hits.len() >= max_hits {
            break;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            ".git" | "target" | "node_modules" | "__pycache__" | ".venv"
        ) {
            continue;
        }
        let p = e.path();
        if p.is_dir() {
            grep_walk(
                &p,
                root,
                needle,
                case_insensitive,
                include_suffix,
                hits,
                max_hits,
            );
        } else if p.is_file() {
            grep_file(
                &p,
                root,
                needle,
                case_insensitive,
                include_suffix,
                hits,
                max_hits,
            );
        }
    }
}

fn grep_file(
    path: &Path,
    root: &Path,
    needle: &str,
    case_insensitive: bool,
    include_suffix: Option<&str>,
    hits: &mut Vec<String>,
    max_hits: usize,
) {
    if let Some(suf) = include_suffix {
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !fname.ends_with(suf) {
            return;
        }
    }
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() > 512 * 1024 {
        return;
    }
    let Ok(txt) = fs::read_to_string(path) else {
        return;
    };
    let rel = path.strip_prefix(root).unwrap_or(path).display();
    for (idx, line) in txt.lines().enumerate() {
        let matched = if case_insensitive {
            line.to_ascii_lowercase().contains(needle)
        } else {
            line.contains(needle)
        };
        if matched {
            let trimmed = line.trim();
            let clipped: String = if trimmed.chars().count() > 240 {
                let h: String = trimmed.chars().take(240).collect();
                format!("{h}…")
            } else {
                trimmed.to_string()
            };
            hits.push(format!("{rel}:{}: {clipped}", idx + 1));
            if hits.len() >= max_hits {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_blocks_escape_and_tools_edit_and_grep() {
        let dir = std::env::temp_dir().join(format!("nk_tools_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert!(resolve_sandboxed(&dir, "../../etc/passwd").is_err());

        execute_tool(
            &dir,
            "write_file",
            &serde_json::json!({"path": "demo.txt", "content": "alpha\nbeta\n"}),
            None,
        )
        .unwrap();
        execute_tool(
            &dir,
            "edit_file",
            &serde_json::json!({"path": "demo.txt", "target": "beta", "replacement": "gamma"}),
            None,
        )
        .unwrap();
        let (_, grep_out) = execute_tool(
            &dir,
            "grep_search",
            &serde_json::json!({"query": "GAMMA", "case_insensitive": true}),
            None,
        )
        .unwrap();
        assert!(grep_out.contains("demo.txt:2: gamma"));

        // Verify edit_file rejects empty target and ambiguous duplicate targets unless replace_all=true
        assert!(
            execute_tool(
                &dir,
                "edit_file",
                &serde_json::json!({"path": "demo.txt", "target": "", "replacement": "x"}),
                None
            )
            .is_err()
        );
        execute_tool(
            &dir,
            "write_file",
            &serde_json::json!({"path": "dup.txt", "content": "foo\nfoo\n"}),
            None,
        )
        .unwrap();
        assert!(
            execute_tool(
                &dir,
                "edit_file",
                &serde_json::json!({"path": "dup.txt", "target": "foo", "replacement": "bar"}),
                None
            )
            .is_err()
        );
        execute_tool(&dir, "edit_file", &serde_json::json!({"path": "dup.txt", "target": "foo", "replacement": "bar", "replace_all": true}), None).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("dup.txt")).unwrap(),
            "bar\nbar\n"
        );

        // Verify CRLF tolerance in edit_file
        execute_tool(
            &dir,
            "write_file",
            &serde_json::json!({"path": "win.txt", "content": "one\r\ntwo\r\n"}),
            None,
        )
        .unwrap();
        execute_tool(&dir, "edit_file", &serde_json::json!({"path": "win.txt", "target": "one\ntwo", "replacement": "one\nthree"}), None).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("win.txt")).unwrap(),
            "one\r\nthree\r\n"
        );

        // Verify read_file enforces 6000-char cap + minified line truncation cleanly
        let huge_line = "a".repeat(20_000);
        let huge_file = (0..100)
            .map(|i| format!("line{i}: {}", "x".repeat(120)))
            .collect::<Vec<_>>()
            .join("\n");
        execute_tool(
            &dir,
            "write_file",
            &serde_json::json!({"path": "min.js", "content": huge_line}),
            None,
        )
        .unwrap();
        execute_tool(
            &dir,
            "write_file",
            &serde_json::json!({"path": "big.txt", "content": huge_file}),
            None,
        )
        .unwrap();
        let (_, min_out) = execute_tool(
            &dir,
            "read_file",
            &serde_json::json!({"path": "min.js"}),
            None,
        )
        .unwrap();
        assert!(min_out.len() < 800 && min_out.contains("line truncated"));
        let (_, big_out) = execute_tool(
            &dir,
            "read_file",
            &serde_json::json!({"path": "big.txt"}),
            None,
        )
        .unwrap();
        assert!(big_out.len() < 6400 && big_out.contains("start_line="));

        // Verify instant process-group abort on a sleeping shell command
        let handle = ActiveCommandHandle::new();
        let h_bg = handle.clone();
        let d_bg = dir.clone();
        let t0 = Instant::now();
        let th = std::thread::spawn(move || {
            let _ = execute_tool(
                &d_bg,
                "run_command",
                &serde_json::json!({"command": "sleep 30"}),
                Some(&h_bg),
            );
        });
        std::thread::sleep(Duration::from_millis(120));
        handle.abort();
        th.join().unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "abort took too long: {:?}",
            t0.elapsed()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn smart_command_filter_strips_ansi_and_progress_floods() {
        let before = tokens_saved_by_filter();
        let noisy = "\x1b[1;32m   Compiling\x1b[0m foo v0.1.0\n\
                     \x1b[1;32m   Compiling\x1b[0m bar v0.2.0\n\
                     Downloading [=>   ] 10%\rDownloading [====>] 100%\n\
                     running 3 tests\n\
                     test alpha ... ok\n\
                     test beta ... ok\n\
                     test gamma ... FAILED\n\
                     failures:\n\
                     thread 'gamma' panicked at src/lib.rs:42: assertion failed\n\
                     test result: FAILED. 2 passed; 1 failed\n";
        let clean = compress_command_output(noisy);
        assert!(
            !clean.contains("\x1b["),
            "ANSI escape sequences must be stripped"
        );
        assert!(
            clean.contains("build/download progress line(s) omitted"),
            "progress lines should collapse: {clean}"
        );
        assert!(
            clean.contains("2 passing test line(s) omitted"),
            "passing tests should collapse when a test failed: {clean}"
        );
        assert!(clean.contains("test gamma ... FAILED"));
        assert!(clean.contains("panicked at src/lib.rs:42"));
        assert!(tokens_saved_by_filter() >= before);
    }

    #[test]
    fn glob_move_delete_image_and_cwd_timeout_tools_work() {
        let dir = std::env::temp_dir().join(format!("nk_tools_ext_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("sub/nested")).unwrap();
        fs::write(dir.join("sub/nested/mod.rs"), "fn hi() {}\n").unwrap();
        fs::write(dir.join("sub/other.txt"), "hello\n").unwrap();

        assert!(glob_match("a/**/b", "a/b"));
        assert!(glob_match("a/**/b", "a/x/y/b"));
        assert!(!glob_match("a/**/b", "a/xb"));

        let (sum, body) = execute_tool(
            &dir,
            "glob_files",
            &serde_json::json!({"pattern": "**/*.rs"}),
            None,
        )
        .unwrap();
        assert_eq!(sum, "1 match(es)");
        assert!(body.contains("sub/nested/mod.rs"), "got: {body}");

        // Move and delete
        execute_tool(
            &dir,
            "move_file",
            &serde_json::json!({"from": "sub/other.txt", "to": "sub/moved.txt"}),
            None,
        )
        .unwrap();
        assert!(dir.join("sub/moved.txt").is_file());
        execute_tool(
            &dir,
            "delete_file",
            &serde_json::json!({"path": "sub/moved.txt"}),
            None,
        )
        .unwrap();
        assert!(!dir.join("sub/moved.txt").exists());

        // Minimal 1x1 PNG header for read_image dimension probing
        let png_hdr: [u8; 24] = [
            0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H',
            b'D', b'R', 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x20,
        ];
        fs::write(dir.join("preview.png"), png_hdr).unwrap();
        let (isum, irep, uri) = load_workspace_image(&dir, "preview.png").unwrap();
        assert!(isum.contains("16x32"), "got: {isum}");
        assert!(irep.contains("image/png"));
        assert!(uri.starts_with("data:image/png;base64,"));

        // run_command with custom cwd and 1s timeout
        let (_, pwd_out) = execute_tool(
            &dir,
            "run_command",
            &serde_json::json!({"command": "pwd", "cwd": "sub/nested"}),
            None,
        )
        .unwrap();
        assert!(pwd_out.contains("sub/nested"), "got: {pwd_out}");

        let to_err = execute_tool(
            &dir,
            "run_command",
            &serde_json::json!({"command": "sleep 5", "timeout_secs": 1}),
            None,
        )
        .unwrap_err();
        assert!(to_err.contains("timed out after 1s"), "got: {to_err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
