//! Multi-LLM tool-using subagent system (`research`, `reviewer`, `worker` + `.nk/agents/*.md`
//! & `.agents/agents/*.md`) integrated live with the under-input DECSTBM `TaskTray`.
//!
//! Key capabilities:
//! - Subagents run in **isolated child context windows** so reading 10+ files or logs never bloats
//!   the main conversation's context window (saving 50–80% of main-session prompt tokens!).
//! - Each subagent can route to a **different LLM or provider** (e.g. main agent on `corp/claude-sonnet-4`
//!   or `Qwen4-35B`, subagents on free local `local/qwen3.5-9b` or fast `gemini/gemini-2.5-flash`) via
//!   per-call `model`, `.md` frontmatter `model:`, or `cfg.subagent_model` — while enforcing workspace
//!   `allowed_providers` privacy policies!
//! - Concurrent subagents update their individual live status rows underneath the input bar (`TaskTray`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static TOTAL_CHILD_TOKENS: AtomicUsize = AtomicUsize::new(0);

/// Cumulative prompt+generation tokens executed inside isolated subagent child contexts
/// (kept out of the main conversation's quadratic prompt window).
pub fn total_isolated_child_tokens() -> usize {
    TOTAL_CHILD_TOKENS.load(Ordering::Relaxed)
}

use super::client::NkClient;
use super::config::{self, AgentConfig, nk_home_dir};
use super::dock::{TaskTray, TrayTaskKind};
use super::session::{self, strip_think_blocks};
use super::skills::{SkillMeta, load_skill_body, parse_frontmatter};
use super::tools;

#[derive(Debug, Clone)]
pub struct SubagentDef {
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    /// Optional pinned `provider/model` or `model` from frontmatter.
    pub model: Option<String>,
    /// Optional reasoning effort override (defaults to `"low"` for fast, token-lean subagent steps).
    pub effort: Option<String>,
    pub read_only: bool,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct SubagentTaskSpec {
    pub role: String,
    pub prompt: String,
    pub model_override: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SubagentRunOutcome {
    pub role: String,
    pub model_label: String,
    pub prompt: String,
    pub output: String,
    pub steps: usize,
    pub tool_calls: usize,
    pub child_tokens_used: usize,
}

pub fn builtin_subagents() -> Vec<SubagentDef> {
    vec![
        SubagentDef {
            name: "research".into(),
            description: "Fast read-only codebase explorer & log analyzer; searches and reads multiple files in an isolated context and returns concise file:line findings.".into(),
            system_prompt: "You are `research`, a fast, accurate read-only codebase research subagent for NulKast-LLM. \
                Use `repo_map`, `grep_search`, `list_dir`, and `read_file` to gather exact facts. \
                Return a concise, high-signal report with exact `file:line` references. Never pad with filler.".into(),
            model: None,
            effort: Some("low".into()),
            read_only: true,
            source: "built-in".into(),
        },
        SubagentDef {
            name: "reviewer".into(),
            description: "Read-only code, security, concurrency, and regression reviewer.".into(),
            system_prompt: "You are `reviewer`, a senior staff systems & security code reviewer. \
                Inspect target code using read-only tools and report only concrete bugs, race conditions, edge cases, \
                or architectural violations with exact `file:line` citations and minimal fixes.".into(),
            model: None,
            effort: Some("medium".into()),
            read_only: true,
            source: "built-in".into(),
        },
        SubagentDef {
            name: "worker".into(),
            description: "Focused implementation subagent capable of reading and editing scoped workspace files.".into(),
            system_prompt: "You are `worker`, a focused coding subagent. Inspect target files before editing, \
                apply minimal surgical changes, and return a brief summary of files modified and verification results.".into(),
            model: None,
            effort: Some("low".into()),
            read_only: false,
            source: "built-in".into(),
        },
    ]
}

/// Discover custom `.md` subagent definitions from `.nk/agents/*.md`, `.agents/agents/*.md`
/// (walking up to repo root), and `~/.nk/agents/*.md`, merged ahead of built-in defaults.
pub fn discover_subagents(workspace: &Path) -> Vec<SubagentDef> {
    let mut dirs: Vec<(PathBuf, &'static str)> = Vec::new();
    let mut cur_opt = workspace
        .canonicalize()
        .ok()
        .or_else(|| Some(workspace.to_path_buf()));
    let mut depth = 0usize;
    while let Some(cur) = cur_opt {
        dirs.push((cur.join(".nk").join("agents"), "workspace:.nk/agents"));
        dirs.push((
            cur.join(".agents").join("agents"),
            "workspace:.agents/agents",
        ));
        if cur.join(".git").exists() || depth >= 6 {
            break;
        }
        cur_opt = cur.parent().map(Path::to_path_buf);
        depth += 1;
    }
    dirs.push((nk_home_dir().join("agents"), "global:~/.nk/agents"));

    let mut seen_canon = BTreeSet::new();
    let mut seen_names = BTreeSet::new();
    let mut defs = Vec::new();

    for (dir, label) in dirs {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            if let Ok(canon) = p.canonicalize()
                && !seen_canon.insert(canon)
            {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&p) else {
                continue;
            };
            let (fm, body) = parse_frontmatter(&raw);
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("agent")
                .to_string();
            let name = fm
                .iter()
                .find(|(k, _)| k == "name")
                .map(|(_, v)| v.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or(stem);
            if !seen_names.insert(name.to_ascii_lowercase()) {
                continue;
            }
            let description = fm
                .iter()
                .find(|(k, _)| k == "description")
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| "Custom workspace subagent.".to_string());
            let model = fm
                .iter()
                .find(|(k, _)| k == "model")
                .map(|(_, v)| v.trim().to_string())
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("inherit"));
            let effort = fm
                .iter()
                .find(|(k, _)| k == "effort" || k == "reasoning_effort")
                .and_then(|(_, v)| config::normalize_effort(v).ok());
            // Honor either `read_only: true/false` OR Antigravity `enable_write_tools: true/false`
            let read_only = if let Some((_, ro)) = fm.iter().find(|(k, _)| k == "read_only") {
                !matches!(ro.to_ascii_lowercase().as_str(), "false" | "0" | "no")
            } else if let Some((_, ew)) = fm.iter().find(|(k, _)| k == "enable_write_tools") {
                !matches!(ew.to_ascii_lowercase().as_str(), "true" | "1" | "yes")
            } else {
                true
            };
            let sys = if body.trim().is_empty() {
                format!("You are `{name}`. {description}")
            } else {
                body.trim().chars().take(8000).collect()
            };
            defs.push(SubagentDef {
                name,
                description,
                system_prompt: sys,
                model,
                effort,
                read_only,
                source: label.to_string(),
            });
        }
    }

    for b in builtin_subagents() {
        if seen_names.insert(b.name.to_ascii_lowercase()) {
            defs.push(b);
        }
    }

    defs
}

/// Build the OpenAI tool schema for `invoke_subagent`, dynamically listing available roles.
pub fn invoke_subagent_tool_schema(defs: &[SubagentDef]) -> serde_json::Value {
    let roles_summary: String = defs
        .iter()
        .take(12)
        .map(|d| {
            let rw = if d.read_only { "ro" } else { "rw" };
            let m = d
                .model
                .as_deref()
                .map(|x| format!(", model={x}"))
                .unwrap_or_default();
            format!("{} ({rw}{m})", d.name)
        })
        .collect::<Vec<_>>()
        .join(", ");

    serde_json::json!({
        "type": "function",
        "function": {
            "name": "invoke_subagent",
            "description": format!(
                "Delegate a research, review, or coding subtask (or parallel array of `tasks`) to an isolated subagent context to save main-context tokens. Available roles: [{roles_summary}]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "description": "Subagent role name (default 'research')."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Clear, self-contained task instructions and what to return."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model or `provider/model` override for this subagent."
                    },
                    "tasks": {
                        "type": "array",
                        "description": "Optional batch of parallel subagents to run concurrently (up to 4).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": { "type": "string" },
                                "prompt": { "type": "string" },
                                "model": { "type": "string" }
                            },
                            "required": ["prompt"]
                        }
                    }
                }
            }
        }
    })
}

/// Resolve `(provider_name, NkClient, model_id)` for a subagent, honoring:
/// `task.model_override` > `def.model` > `cfg.subagent_model` > parent `(parent_provider, parent_model)`,
/// while strictly enforcing workspace `allowed_providers` privacy policy!
pub fn resolve_subagent_client(
    cfg: &AgentConfig,
    local_url: &str,
    parent_provider: &str,
    parent_client: &NkClient,
    parent_model: &str,
    def: &SubagentDef,
    task_model_override: Option<&str>,
) -> Result<(String, NkClient, String), String> {
    let chosen_spec = task_model_override
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("inherit"))
        .or(def.model.as_deref())
        .or_else(|| {
            cfg.subagent_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("inherit"))
        });

    let Some(spec) = chosen_spec else {
        return Ok((
            parent_provider.to_string(),
            parent_client.clone(),
            parent_model.to_string(),
        ));
    };

    if let Some((prov, bare_model)) = cfg.split_provider_model(spec) {
        let (pname, pcfg) = cfg.resolve_provider(Some(prov), local_url, false)?;
        let client = NkClient::from_provider(pname.clone(), pcfg)?;
        return Ok((pname, client, bare_model.to_string()));
    }

    // Bare model name on the parent provider (already verified against `allowed_providers`)
    cfg.check_provider_allowed(parent_provider)?;
    Ok((
        parent_provider.to_string(),
        parent_client.clone(),
        spec.to_string(),
    ))
}

fn short_badge(provider: &str, model: &str) -> String {
    let m = model.rsplit('/').next().unwrap_or(model);
    let m_clean = m.strip_prefix("ollama:").unwrap_or(m);
    let m_short: String = if m_clean.chars().count() > 18 {
        let h: String = m_clean.chars().take(17).collect();
        format!("{h}…")
    } else {
        m_clean.to_string()
    };
    if provider == "local" {
        m_short
    } else {
        format!("{provider}/{m_short}")
    }
}

fn subagent_tool_schemas(allow_writes: bool, has_skills: bool) -> Vec<serde_json::Value> {
    // Subagents get workspace exploration tools (excluding recursive `invoke_subagent` / session `read_turn`)
    let mut list: Vec<serde_json::Value> = if allow_writes {
        tools::builtin_tool_schemas()
    } else {
        tools::readonly_tool_schemas()
    }
    .into_iter()
    .filter(|t| {
        let n = t
            .pointer("/function/name")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        !matches!(n, "search_history" | "read_turn" | "invoke_subagent")
    })
    .collect();

    if has_skills {
        list.push(serde_json::json!({
            "type": "function",
            "function": {
                "name": "load_skill",
                "description": "Load full instructions for a named workspace skill.",
                "parameters": {
                    "type": "object",
                    "properties": { "name": { "type": "string" } },
                    "required": ["name"]
                }
            }
        }));
    }
    list
}

/// Execute 1..=6 subagent tasks in parallel, streaming live per-agent progress directly into
/// the under-input `TaskTray`!
#[allow(clippy::too_many_arguments)]
pub async fn run_subagents_parallel(
    specs: Vec<SubagentTaskSpec>,
    defs: &[SubagentDef],
    skills: &[SkillMeta],
    cfg: &AgentConfig,
    local_url: &str,
    parent_provider: &str,
    parent_client: &NkClient,
    parent_model: &str,
    parent_mode: &str,
    parent_auto_yes: bool,
    workspace: &Path,
    tray: &TaskTray,
    cancel: &Arc<AtomicBool>,
    tool_max_chars: usize,
    smart_filter: bool,
) -> Vec<Result<SubagentRunOutcome, String>> {
    let max_parallel = specs.len().clamp(1, 6);
    let mut handles = Vec::with_capacity(max_parallel);

    for spec in specs.into_iter().take(6) {
        let role_req = if spec.role.trim().is_empty() {
            "research"
        } else {
            spec.role.trim()
        };
        let def = defs
            .iter()
            .find(|d| d.name.eq_ignore_ascii_case(role_req))
            .cloned()
            .unwrap_or_else(|| SubagentDef {
                name: role_req.to_string(),
                description: "Ad-hoc research subagent".into(),
                system_prompt: format!(
                    "You are `{role_req}`, a concise subagent worker. Use read-only tools to answer accurately."
                ),
                model: None,
                effort: Some("low".into()),
                read_only: true,
                source: "ad-hoc".into(),
            });

        let client_res = resolve_subagent_client(
            cfg,
            local_url,
            parent_provider,
            parent_client,
            parent_model,
            &def,
            spec.model_override.as_deref(),
        );
        let (prov_name, sub_client, sub_model) = match client_res {
            Ok(triple) => triple,
            Err(e) => {
                handles.push(tokio::spawn(async move { Err(e) }));
                continue;
            }
        };

        // Pre-register every subagent row synchronously BEFORE `tokio::spawn` so all concurrent
        // subagents push the input box upward together on frame 1 (`TaskTray::begin` auto-numbers
        // duplicate roles like `sub:research`, `sub:research#2`, `sub:research#3`)!
        let badge = short_badge(&prov_name, &sub_model);
        let base_label = format!("sub:{}", def.name);
        let prompt_preview: String = spec
            .prompt
            .lines()
            .next()
            .unwrap_or(&spec.prompt)
            .chars()
            .take(48)
            .collect();
        let guard = tray.begin(
            TrayTaskKind::Subagent,
            &base_label,
            &badge,
            format!("starting: {prompt_preview}"),
        );

        let ws = workspace.to_path_buf();
        let tray_c = tray.clone();
        let cancel_c = Arc::clone(cancel);
        let skills_c = skills.to_vec();
        let allow_writes = !def.read_only && parent_mode == "agent" && parent_auto_yes;
        let econ_aggressive = cfg.effective_economy_mode() == "aggressive";

        handles.push(tokio::spawn(async move {
            let sub_badge_tag = format!("sub:{}", def.name);
            let sub_tools = subagent_tool_schemas(allow_writes, !skills_c.is_empty());
            let mut msgs = vec![
                serde_json::json!({"role": "system", "content": def.system_prompt}),
                serde_json::json!({"role": "user", "content": spec.prompt.clone()}),
            ];
            let sub_effort = if econ_aggressive {
                "off"
            } else {
                def.effort.as_deref().unwrap_or("low")
            };
            let max_steps = 10usize;
            let mut steps_used = 0usize;
            let mut tool_calls_used = 0usize;
            let mut child_tokens = 0usize;
            let mut final_text = String::new();

            for step in 0..max_steps {
                if cancel_c.load(Ordering::Relaxed) {
                    return Err("subagent cancelled (Esc)".to_string());
                }
                steps_used = step + 1;
                guard.set_activity(format!("step {} · thinking ({prompt_preview})", step + 1));

                let turn = sub_client
                    .stream_chat(
                        &sub_model,
                        &msgs,
                        if sub_tools.is_empty() {
                            None
                        } else {
                            Some(&sub_tools)
                        },
                        Some(0.3),
                        2048,
                        Some(sub_effort),
                        &cancel_c,
                        |st| {
                            guard.set_activity(format!("step {} · {st}", step + 1));
                        },
                        || {},
                        |_| {},
                    )
                    .await?;

                if turn.cancelled || cancel_c.load(Ordering::Relaxed) {
                    return Err("subagent cancelled (Esc)".to_string());
                }
                if let Some(ref p) = turn.perf {
                    child_tokens += p.prompt_tokens + p.generated_tokens;
                } else {
                    child_tokens += (turn.content.len() / 3).max(16);
                }

                if turn.tool_calls.is_empty() {
                    let clean = strip_think_blocks(&turn.content);
                    final_text = if clean.is_empty() {
                        turn.content.trim().to_string()
                    } else {
                        clean
                    };
                    break;
                }

                let tc_json: Vec<serde_json::Value> =
                    turn.tool_calls.iter().map(|t| t.to_openai_json()).collect();
                let mut asst_obj = turn.extra_fields.clone();
                asst_obj.insert("role".into(), serde_json::Value::String("assistant".into()));
                asst_obj.insert("content".into(), serde_json::Value::String(turn.content));
                if !turn.reasoning_content.is_empty() && !sub_client.is_local_nulkast() {
                    asst_obj.insert(
                        "reasoning_content".into(),
                        serde_json::Value::String(turn.reasoning_content),
                    );
                }
                asst_obj.insert("tool_calls".into(), serde_json::Value::Array(tc_json));
                msgs.push(serde_json::Value::Object(asst_obj));

                // Execute consecutive read-only subagent tools in parallel AND surface each child
                // tool / command live in `TaskTray` underneath the input bar!
                let mut i = 0usize;
                while i < turn.tool_calls.len() {
                    if cancel_c.load(Ordering::Relaxed) {
                        return Err("subagent cancelled (Esc)".to_string());
                    }
                    let is_ro_batchable = |name: &str| {
                        matches!(
                            name,
                            "read_file" | "list_dir" | "grep_search" | "repo_map" | "load_skill"
                        )
                    };
                    if is_ro_batchable(&turn.tool_calls[i].name) {
                        let mut end = i + 1;
                        while end < turn.tool_calls.len()
                            && is_ro_batchable(&turn.tool_calls[end].name)
                        {
                            end += 1;
                        }
                        let batch = &turn.tool_calls[i..end];
                        if batch.len() >= 2 {
                            let names_csv = batch
                                .iter()
                                .map(|t| t.name.as_str())
                                .collect::<Vec<_>>()
                                .join(", ");
                            guard.set_activity(format!(
                                "step {} · {} parallel tools ({names_csv})",
                                step + 1,
                                batch.len()
                            ));
                            let mut sub_handles = Vec::with_capacity(batch.len());
                            for tc in batch {
                                let parsed_args: serde_json::Value =
                                    serde_json::from_str(&tc.arguments)
                                        .unwrap_or_else(|_| serde_json::json!({}));
                                let hint = parsed_args
                                    .get("path")
                                    .or_else(|| parsed_args.get("query"))
                                    .or_else(|| parsed_args.get("name"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or(".");
                                let child_tg = tray_c.begin(
                                    TrayTaskKind::Tool,
                                    tc.name.clone(),
                                    sub_badge_tag.clone(),
                                    hint.to_string(),
                                );
                                let ws_cl = ws.clone();
                                let sk_cl = skills_c.clone();
                                let tname_cl = tc.name.clone();
                                sub_handles.push(tokio::task::spawn_blocking(move || {
                                    let res = if tname_cl == "load_skill" {
                                        let sname = parsed_args
                                            .get("name")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        load_skill_body(&sk_cl, sname, tool_max_chars)
                                    } else {
                                        tools::execute_tool_with_opts(
                                            &ws_cl,
                                            &tname_cl,
                                            &parsed_args,
                                            None,
                                            tool_max_chars,
                                            smart_filter,
                                        )
                                    };
                                    let sum = res
                                        .as_ref()
                                        .map(|(s, _)| s.clone())
                                        .unwrap_or_else(|e| format!("error: {e}"));
                                    child_tg.finish(sum, 0);
                                    res
                                }));
                            }
                            for (tc, sh) in batch.iter().zip(sub_handles) {
                                let exec_res = sh
                                    .await
                                    .map_err(|e| format!("subagent tool task panicked: {e}"))?;
                                tool_calls_used += 1;
                                let content_out = match exec_res {
                                    Ok((_, out)) => out,
                                    Err(e) => format!("ERROR: {e}"),
                                };
                                msgs.push(serde_json::json!({
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "name": tc.name,
                                    "content": content_out
                                }));
                            }
                            i = end;
                            continue;
                        }
                    }

                    let tc = &turn.tool_calls[i];
                    let parsed_args: serde_json::Value = serde_json::from_str(&tc.arguments)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    let arg_hint = parsed_args
                        .get("path")
                        .or_else(|| parsed_args.get("query"))
                        .or_else(|| parsed_args.get("command"))
                        .or_else(|| parsed_args.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or(".");
                    guard.set_activity(format!("step {} · {}({arg_hint})", step + 1, tc.name));

                    let is_write =
                        matches!(tc.name.as_str(), "edit_file" | "write_file" | "run_command");
                    let exec_res = if is_write && !allow_writes {
                        Err("write tools are disabled for this read-only subagent".to_string())
                    } else if tc.name == "load_skill" {
                        let child_tg = tray_c.begin(
                            TrayTaskKind::Tool,
                            "load_skill",
                            sub_badge_tag.clone(),
                            arg_hint.to_string(),
                        );
                        let sname = parsed_args
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let r = load_skill_body(&skills_c, sname, tool_max_chars);
                        child_tg.finish(
                            r.as_ref()
                                .map(|(s, _)| s.clone())
                                .unwrap_or_else(|e| format!("error: {e}")),
                            0,
                        );
                        r
                    } else if tc.name == "run_command" {
                        let short_cmd: String = arg_hint.chars().take(56).collect();
                        let child_tg = tray_c.begin(
                            TrayTaskKind::Command,
                            "cmd",
                            sub_badge_tag.clone(),
                            short_cmd,
                        );
                        let sub_cmd_handle = tools::ActiveCommandHandle::new();
                        let cmd_watcher_h = sub_cmd_handle.clone();
                        let cancel_watcher = Arc::clone(&cancel_c);
                        let tray_watcher = tray_c.clone();
                        let sub_tag_w = sub_badge_tag.clone();
                        let task_id = child_tg.id();
                        let done_flag = Arc::new(AtomicBool::new(false));
                        let done_bg = Arc::clone(&done_flag);
                        let watcher = std::thread::spawn(move || {
                            let mut last_pid = 0u32;
                            while !done_bg.load(Ordering::Relaxed) {
                                if cancel_watcher.load(Ordering::Relaxed) {
                                    cmd_watcher_h.abort();
                                    break;
                                }
                                let pid = cmd_watcher_h.get();
                                if pid != 0 && pid != last_pid {
                                    last_pid = pid;
                                    tray_watcher
                                        .update_badge(task_id, format!("{sub_tag_w} · pid:{pid}"));
                                }
                                std::thread::sleep(std::time::Duration::from_millis(10));
                            }
                        });
                        let ws_cl = ws.clone();
                        let tname_cl = tc.name.clone();
                        let args_cl = parsed_args.clone();
                        let r = tokio::task::spawn_blocking(move || {
                            tools::execute_tool_with_opts(
                                &ws_cl,
                                &tname_cl,
                                &args_cl,
                                Some(&sub_cmd_handle),
                                tool_max_chars,
                                smart_filter,
                            )
                        })
                        .await
                        .map_err(|e| format!("subagent tool task panicked: {e}"))?;
                        done_flag.store(true, Ordering::Relaxed);
                        let _ = watcher.join();
                        child_tg.finish(
                            r.as_ref()
                                .map(|(s, _)| s.clone())
                                .unwrap_or_else(|e| format!("error: {e}")),
                            0,
                        );
                        r
                    } else {
                        let child_tg = tray_c.begin(
                            TrayTaskKind::Tool,
                            tc.name.clone(),
                            sub_badge_tag.clone(),
                            arg_hint.to_string(),
                        );
                        let ws_cl = ws.clone();
                        let tname_cl = tc.name.clone();
                        let args_cl = parsed_args.clone();
                        let r = tokio::task::spawn_blocking(move || {
                            tools::execute_tool_with_opts(
                                &ws_cl,
                                &tname_cl,
                                &args_cl,
                                None,
                                tool_max_chars,
                                smart_filter,
                            )
                        })
                        .await
                        .map_err(|e| format!("subagent tool task panicked: {e}"))?;
                        child_tg.finish(
                            r.as_ref()
                                .map(|(s, _)| s.clone())
                                .unwrap_or_else(|e| format!("error: {e}")),
                            0,
                        );
                        r
                    };

                    tool_calls_used += 1;
                    let content_out = match exec_res {
                        Ok((_, out)) => out,
                        Err(e) => format!("ERROR: {e}"),
                    };
                    msgs.push(serde_json::json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": content_out
                    }));
                    i += 1;
                }
                // Keep subagent internal context lean across multi-step searches
                let _ = session::shake_messages(&mut msgs, 4);
            }

            if final_text.is_empty() {
                final_text = "(subagent reached step limit without final summary)".to_string();
            }
            TOTAL_CHILD_TOKENS.fetch_add(child_tokens, Ordering::Relaxed);
            guard.finish(
                format!("done ({steps_used} step(s), {tool_calls_used} tool(s))"),
                child_tokens,
            );
            Ok(SubagentRunOutcome {
                role: def.name,
                model_label: format!("{prov_name}/{sub_model}"),
                prompt: spec.prompt,
                output: final_text,
                steps: steps_used,
                tool_calls: tool_calls_used,
                child_tokens_used: child_tokens,
            })
        }));
    }

    let mut outcomes = Vec::with_capacity(handles.len());
    for h in handles {
        match h.await {
            Ok(res) => outcomes.push(res),
            Err(e) => outcomes.push(Err(format!("subagent join error: {e}"))),
        }
    }
    outcomes
}

/// Scaffold `.nk/agents/<name>.md` when the user runs `/agents new <name> [prov/model]`.
pub fn scaffold_subagent(
    workspace: &Path,
    raw_name: &str,
    pinned_model: Option<&str>,
) -> Result<PathBuf, String> {
    let clean: String = raw_name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let name = clean.trim_matches('-');
    if name.is_empty() {
        return Err("invalid subagent name".into());
    }
    let dir = workspace.join(".nk").join("agents");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{name}.md"));
    if path.exists() {
        return Err(format!(
            "subagent `{name}` already exists at {}",
            path.display()
        ));
    }
    let model_line = match pinned_model.map(str::trim).filter(|s| !s.is_empty()) {
        Some(m) => format!("model: {m}\n"),
        None => "# model: local/qwen3.5-9b   # optional: pin a fast/cheap or local LLM for this subagent\n".to_string(),
    };
    let doc = format!(
        "---\n\
         name: {name}\n\
         description: \"Specialized subagent for {name} tasks.\"\n\
         {model_line}\
         effort: low\n\
         read_only: true\n\
         ---\n\n\
         # {name}\n\n\
         You are `{name}`, a focused specialist subagent. Inspect relevant files first and return concise, actionable findings with `file:line` citations.\n"
    );
    fs::write(&path, doc).map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_custom_and_builtin_subagents_and_routes_models() {
        let dir = std::env::temp_dir().join(format!("nk_subagents_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let adir = dir.join(".agents/agents");
        fs::create_dir_all(&adir).unwrap();
        fs::write(
            adir.join("sql-auditor.md"),
            "---\nname: sql-auditor\ndescription: \"Audit SQLite WAL queries\"\nmodel: gemini/gemini-2.5-flash\nenable_write_tools: false\n---\nCheck indexes.\n",
        )
        .unwrap();

        let defs = discover_subagents(&dir);
        let custom = defs
            .iter()
            .find(|d| d.name == "sql-auditor")
            .expect("custom agent");
        assert!(custom.read_only);
        assert_eq!(custom.model.as_deref(), Some("gemini/gemini-2.5-flash"));
        assert!(defs.iter().any(|d| d.name == "research"));
        assert!(defs.iter().any(|d| d.name == "reviewer"));
        assert!(defs.iter().any(|d| d.name == "worker"));

        // Verify multi-LLM routing + workspace allowed_providers privacy lock!
        let mut cfg = AgentConfig::default();
        cfg.providers.insert(
            "gemini".into(),
            config::ProviderConfig::local_nulkast(
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ),
        );
        cfg.providers.insert(
            "corp".into(),
            config::ProviderConfig::local_nulkast("https://gw.corp.internal/v1"),
        );
        let parent_client = NkClient::new("http://127.0.0.1:8205".into());
        let (prov, _, mid) = resolve_subagent_client(
            &cfg,
            "http://127.0.0.1:8205",
            "corp",
            &parent_client,
            "claude-sonnet-4",
            custom,
            None,
        )
        .unwrap();
        assert_eq!(prov, "gemini");
        assert_eq!(mid, "gemini-2.5-flash");

        // Locking workspace to `allowed_providers = ["corp"]` MUST block `gemini` subagent!
        cfg.allowed_providers = vec!["corp".into()];
        assert!(
            resolve_subagent_client(
                &cfg,
                "http://127.0.0.1:8205",
                "corp",
                &parent_client,
                "claude-sonnet-4",
                custom,
                None,
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
