//! MCP (Model Context Protocol) client reading `~/.nk/mcp.json` and workspace `.nk/mcp.json`.
//!
//! Supports:
//! - Stdio JSON-RPC 2.0 servers (`"command"`, `"args"`, `"env"`) with strict per-request timeouts
//! - Streamable HTTP / SSE JSON-RPC 2.0 servers (`"url"`, optional `"headers"`)
//! - Tools (`tools/list`, `tools/call`), Resources (`resources/list`, `resources/read`),
//!   and Prompts (`prompts/list`, `prompts/get`)

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use super::config::nk_home_dir;

const DEFAULT_MCP_TIMEOUT_SECS: u64 = 30;

#[derive(Debug)]
struct StdioConn {
    child: Child,
    stdin: ChildStdin,
    lines_rx: Receiver<String>,
    next_id: u64,
    timeout: Duration,
}

impl Drop for StdioConn {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl StdioConn {
    fn spawn(
        cmd: &str,
        args: &[String],
        env: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let mut c = Command::new(cmd);
        c.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in env {
            c.env(k, v);
        }
        let mut child = c
            .spawn()
            .map_err(|e| format!("failed to spawn MCP `{cmd}`: {e}"))?;
        let stdin = child.stdin.take().ok_or("MCP child missing stdin")?;
        let stdout = child.stdout.take().ok_or("MCP child missing stdout")?;

        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                if tx.send(line.clone()).is_err() {
                    break;
                }
                line.clear();
            }
        });

        let mut conn = Self {
            child,
            stdin,
            lines_rx: rx,
            next_id: 1,
            timeout,
        };
        let _ = conn.request(
            "initialize",
            serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "nk-rust-cli", "version": "1.3"}
            }),
        )?;
        // MCP 2024-11-05 spec requires `notifications/initialized` after `initialize` response
        // before strict servers (FastMCP / TypeScript MCP SDK) accept `tools/list`.
        conn.notify("notifications/initialized", serde_json::json!({}))?;
        Ok(conn)
    }

    fn notify(&mut self, method: &str, params: serde_json::Value) -> Result<(), String> {
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let line = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "{line}").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())
    }

    fn request(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let line = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "{line}").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;

        let deadline = Instant::now() + self.timeout;
        for _ in 0..512 {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(format!(
                    "MCP request `{method}` timed out after {}s",
                    self.timeout.as_secs()
                ));
            };
            let resp_line = match self.lines_rx.recv_timeout(remaining) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "MCP request `{method}` timed out after {}s",
                        self.timeout.as_secs()
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!("MCP server closed stdout on `{method}`"));
                }
            };
            let trimmed = resp_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                continue;
            };
            let Some(resp_id) = val.get("id") else {
                // JSON-RPC notification from server — skip and keep waiting for response `id`.
                continue;
            };
            if resp_id.as_u64() != Some(id) {
                continue;
            }
            if let Some(err) = val.get("error") {
                return Err(format!("MCP error: {err}"));
            }
            return Ok(val
                .get("result")
                .cloned()
                .unwrap_or(serde_json::Value::Null));
        }
        Err(format!(
            "MCP server exceeded notification limit waiting for `{method}`"
        ))
    }
}

#[derive(Debug)]
struct HttpConn {
    url: String,
    headers: BTreeMap<String, String>,
    session_id: Option<String>,
    next_id: u64,
    timeout: Duration,
}

impl HttpConn {
    fn connect(
        url: &str,
        headers: BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let mut conn = Self {
            url: url.to_string(),
            headers,
            session_id: None,
            next_id: 1,
            timeout,
        };
        let _ = conn.request(
            "initialize",
            serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "nk-rust-cli", "version": "1.3"}
            }),
        )?;
        let _ = conn.notify("notifications/initialized", serde_json::json!({}));
        Ok(conn)
    }

    fn post_jsonrpc(&mut self, payload: serde_json::Value) -> Result<String, String> {
        let url = self.url.clone();
        let headers = self.headers.clone();
        let session_id = self.session_id.clone();
        let timeout = self.timeout;
        let handle = std::thread::spawn(move || -> Result<(String, Option<String>), String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("failed to create HTTP runtime: {e}"))?;
            rt.block_on(async move {
                let client = reqwest::Client::builder()
                    .timeout(timeout)
                    .build()
                    .map_err(|e| format!("MCP HTTP client build failed: {e}"))?;
                let mut req = client
                    .post(&url)
                    .header("Content-Type", "application/json")
                    .header("Accept", "application/json, text/event-stream")
                    .json(&payload);
                if let Some(ref sid) = session_id {
                    req = req.header("Mcp-Session-Id", sid);
                }
                for (k, v) in &headers {
                    req = req.header(k.as_str(), v.as_str());
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("MCP HTTP request failed: {e}"))?;
                let new_sid = resp
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let status = resp.status();
                let body = resp
                    .text()
                    .await
                    .map_err(|e| format!("MCP HTTP body read failed: {e}"))?;
                if !status.is_success() {
                    return Err(format!(
                        "MCP HTTP {status}: {}",
                        body.chars().take(240).collect::<String>()
                    ));
                }
                Ok((body, new_sid))
            })
        });
        let (body, new_sid) = handle
            .join()
            .map_err(|_| "MCP HTTP helper thread panicked".to_string())??;
        if let Some(sid) = new_sid {
            self.session_id = Some(sid);
        }
        Ok(body)
    }

    fn notify(&mut self, method: &str, params: serde_json::Value) -> Result<(), String> {
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let _ = self.post_jsonrpc(payload)?;
        Ok(())
    }

    fn request(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let raw = self.post_jsonrpc(payload)?;
        parse_mcp_http_response(&raw, id)
    }
}

/// Parse a JSON-RPC 2.0 response returned either directly as JSON or wrapped in SSE `data:` frames.
pub fn parse_mcp_http_response(raw: &str, expected_id: u64) -> Result<serde_json::Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(serde_json::Value::Null);
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(err) = val.get("error") {
            return Err(format!("MCP error: {err}"));
        }
        return Ok(val
            .get("result")
            .cloned()
            .unwrap_or(serde_json::Value::Null));
    }

    // Parse SSE (`data: {...}`) lines and pick the matching JSON-RPC id (or last valid result).
    let mut fallback: Option<serde_json::Value> = None;
    for line in raw.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let chunk = data.trim();
        if chunk.is_empty() || chunk == "[DONE]" {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(chunk) else {
            continue;
        };
        let is_match = val.get("id").and_then(|v| v.as_u64()) == Some(expected_id);
        if is_match {
            if let Some(err) = val.get("error") {
                return Err(format!("MCP error: {err}"));
            }
            return Ok(val
                .get("result")
                .cloned()
                .unwrap_or(serde_json::Value::Null));
        }
        if val.get("result").is_some() {
            fallback = val.get("result").cloned();
        }
    }
    fallback.ok_or_else(|| "MCP HTTP/SSE response contained no valid JSON-RPC result".into())
}

#[derive(Debug)]
enum McpConn {
    Stdio(StdioConn),
    Http(HttpConn),
}

impl McpConn {
    fn request(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        match self {
            McpConn::Stdio(c) => c.request(method, params),
            McpConn::Http(c) => c.request(method, params),
        }
    }
}

#[derive(Debug, Clone)]
pub struct McpResourceMeta {
    pub server: String,
    pub uri: String,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct McpPromptMeta {
    pub server: String,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Default)]
pub struct McpManager {
    servers: BTreeMap<String, McpConn>,
    tool_map: BTreeMap<String, (String, String)>, // prefixed_name -> (server, raw_tool_name)
    schemas: Vec<serde_json::Value>,
    resources: Vec<McpResourceMeta>,
    prompts: Vec<McpPromptMeta>,
    timeout_secs: u64,
}

impl McpManager {
    #[allow(dead_code)]
    pub fn load_default() -> Self {
        let path = nk_home_dir().join("mcp.json");
        Self::load_from_with_timeout(&path, DEFAULT_MCP_TIMEOUT_SECS)
    }

    /// Load global `~/.nk/mcp.json` merged with optional workspace `.nk/mcp.json`.
    #[allow(dead_code)]
    pub fn load_for_workspace(workspace: &Path) -> Self {
        Self::load_for_workspace_with_timeout(workspace, DEFAULT_MCP_TIMEOUT_SECS)
    }

    /// Load global `~/.nk/mcp.json` merged with optional workspace `.nk/mcp.json` using a custom request timeout.
    pub fn load_for_workspace_with_timeout(workspace: &Path, timeout_secs: u64) -> Self {
        let eff_timeout = timeout_secs.clamp(3, 300);
        let global_path = nk_home_dir().join("mcp.json");
        let mut mgr = Self::load_from_with_timeout(&global_path, eff_timeout);
        let ws_path = workspace.join(".nk").join("mcp.json");
        let g_canon = global_path.canonicalize().ok();
        let w_canon = ws_path.canonicalize().ok();
        if ws_path.is_file() && (g_canon.is_none() || g_canon != w_canon) {
            mgr.merge_from_file(&ws_path);
        }
        mgr
    }

    #[allow(dead_code)]
    pub fn load_from(path: &Path) -> Self {
        Self::load_from_with_timeout(path, DEFAULT_MCP_TIMEOUT_SECS)
    }

    pub fn load_from_with_timeout(path: &Path, timeout_secs: u64) -> Self {
        let mut mgr = Self {
            timeout_secs: timeout_secs.clamp(3, 300),
            ..Self::default()
        };
        mgr.merge_from_file(path);
        mgr
    }

    fn merge_from_file(&mut self, path: &Path) {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return;
        };
        let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return;
        };
        let Some(servers) = doc.get("mcpServers").and_then(|v| v.as_object()) else {
            return;
        };
        let timeout = Duration::from_secs(if self.timeout_secs == 0 {
            DEFAULT_MCP_TIMEOUT_SECS
        } else {
            self.timeout_secs
        });
        for (name, cfg) in servers {
            if self.servers.contains_key(name) {
                continue;
            }
            let conn_opt = if let Some(url) = cfg
                .get("url")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
            {
                let mut headers = BTreeMap::new();
                if let Some(hobj) = cfg.get("headers").and_then(|v| v.as_object()) {
                    for (k, v) in hobj {
                        if let Some(vs) = v.as_str() {
                            headers.insert(k.clone(), vs.to_string());
                        }
                    }
                }
                HttpConn::connect(url, headers, timeout)
                    .ok()
                    .map(McpConn::Http)
            } else if let Some(cmd) = cfg.get("command").and_then(|v| v.as_str()) {
                let args: Vec<String> = cfg
                    .get("args")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut env = BTreeMap::new();
                if let Some(eobj) = cfg.get("env").and_then(|v| v.as_object()) {
                    for (k, v) in eobj {
                        if let Some(vs) = v.as_str() {
                            env.insert(k.clone(), vs.to_string());
                        }
                    }
                }
                StdioConn::spawn(cmd, &args, &env, timeout)
                    .ok()
                    .map(McpConn::Stdio)
            } else {
                None
            };

            if let Some(mut conn) = conn_opt {
                if let Ok(res) = conn.request("tools/list", serde_json::json!({}))
                    && let Some(tools) = res.get("tools").and_then(|t| t.as_array())
                {
                    for t in tools {
                        let Some(raw_name) = t.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let prefixed = format!("mcp_{name}_{raw_name}");
                        let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        let params = t.get("inputSchema").cloned().unwrap_or_else(
                            || serde_json::json!({"type": "object", "properties": {}}),
                        );
                        self.tool_map
                            .insert(prefixed.clone(), (name.clone(), raw_name.to_string()));
                        self.schemas.push(serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": prefixed,
                                "description": format!("[MCP:{name}] {desc}"),
                                "parameters": params
                            }
                        }));
                    }
                }
                if let Ok(res) = conn.request("resources/list", serde_json::json!({}))
                    && let Some(items) = res.get("resources").and_then(|r| r.as_array())
                {
                    for r in items {
                        let Some(uri) = r.get("uri").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let rname = r.get("name").and_then(|v| v.as_str()).unwrap_or(uri);
                        let desc = r.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        self.resources.push(McpResourceMeta {
                            server: name.clone(),
                            uri: uri.to_string(),
                            name: rname.to_string(),
                            description: desc.to_string(),
                        });
                    }
                }
                if let Ok(res) = conn.request("prompts/list", serde_json::json!({}))
                    && let Some(items) = res.get("prompts").and_then(|p| p.as_array())
                {
                    for p in items {
                        let Some(pname) = p.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let desc = p.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        self.prompts.push(McpPromptMeta {
                            server: name.clone(),
                            name: pname.to_string(),
                            description: desc.to_string(),
                        });
                    }
                }
                self.servers.insert(name.clone(), conn);
            }
        }
    }

    pub fn tool_schemas(&self) -> &[serde_json::Value] {
        &self.schemas
    }

    pub fn resource_count(&self) -> usize {
        self.resources.len()
    }

    pub fn prompt_count(&self) -> usize {
        self.prompts.len()
    }

    /// Token-saving lazy MCP proxy: collapses multiple bulky MCP JSON schemas into a single
    /// compact `call_mcp_tool` dispatcher listing available `mcp_<server>_<tool>` names on 1 line each!
    /// Also exposes `mcp_read_resource` / `mcp_get_prompt` only when servers advertise them.
    pub fn tool_schemas_for_budget(&self, lazy_mcp: bool) -> Vec<serde_json::Value> {
        let mut out = if !lazy_mcp || self.schemas.len() <= 1 {
            self.schemas.clone()
        } else {
            let catalog: Vec<String> = self
                .schemas
                .iter()
                .filter_map(|s| {
                    let name = s.pointer("/function/name")?.as_str()?;
                    let desc = s
                        .pointer("/function/description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let short: String = desc.chars().take(72).collect();
                    Some(format!("{name} ({short})"))
                })
                .take(40)
                .collect();
            vec![serde_json::json!({
                "type": "function",
                "function": {
                    "name": "call_mcp_tool",
                    "description": format!(
                        "Invoke any configured MCP tool by name. Available MCP tools: {}",
                        catalog.join("; ")
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "tool": { "type": "string", "description": "Exact MCP tool name (`mcp_<server>_<tool>`)" },
                            "arguments": { "type": "object", "description": "JSON object arguments for the MCP tool" }
                        },
                        "required": ["tool"]
                    }
                }
            })]
        };

        if !self.resources.is_empty() {
            let preview: Vec<String> = self
                .resources
                .iter()
                .take(20)
                .map(|r| {
                    let info = if !r.description.is_empty() {
                        &r.description
                    } else {
                        &r.name
                    };
                    if info.is_empty() {
                        format!("{}:{}", r.server, r.uri)
                    } else {
                        let short: String = info.chars().take(48).collect();
                        format!("{}:{} ({short})", r.server, r.uri)
                    }
                })
                .collect();
            out.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "mcp_read_resource",
                    "description": format!(
                        "Read an MCP resource URI. Available: {}",
                        preview.join(", ")
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server": { "type": "string", "description": "MCP server name" },
                            "uri": { "type": "string", "description": "Resource URI to read" }
                        },
                        "required": ["server", "uri"]
                    }
                }
            }));
        }

        if !self.prompts.is_empty() {
            let preview: Vec<String> = self
                .prompts
                .iter()
                .take(20)
                .map(|p| {
                    if p.description.is_empty() {
                        format!("{}:{}", p.server, p.name)
                    } else {
                        let short: String = p.description.chars().take(48).collect();
                        format!("{}:{} ({short})", p.server, p.name)
                    }
                })
                .collect();
            out.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "mcp_get_prompt",
                    "description": format!(
                        "Fetch an MCP prompt template. Available: {}",
                        preview.join(", ")
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server": { "type": "string", "description": "MCP server name" },
                            "name": { "type": "string", "description": "Prompt name" },
                            "arguments": { "type": "object", "description": "Optional prompt arguments" }
                        },
                        "required": ["server", "name"]
                    }
                }
            }));
        }

        out
    }

    pub fn server_names(&self) -> Vec<String> {
        self.servers.keys().cloned().collect()
    }

    pub fn has_tool(&self, name: &str) -> bool {
        matches!(
            name,
            "call_mcp_tool" | "mcp_read_resource" | "mcp_get_prompt"
        ) || self.tool_map.contains_key(name)
    }

    pub fn call_tool(
        &mut self,
        prefixed: &str,
        args: &serde_json::Value,
    ) -> Result<String, String> {
        if prefixed == "call_mcp_tool" {
            let target = args
                .get("tool")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing `tool` name in `call_mcp_tool`".to_string())?;
            let inner_args = args
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            return self.call_tool_direct(target, &inner_args);
        }
        if prefixed == "mcp_read_resource" {
            let srv = args
                .get("server")
                .and_then(|v| v.as_str())
                .ok_or("missing `server`")?;
            let uri = args
                .get("uri")
                .and_then(|v| v.as_str())
                .ok_or("missing `uri`")?;
            let conn = self
                .servers
                .get_mut(srv)
                .ok_or_else(|| format!("unknown MCP server `{srv}`"))?;
            let res = conn.request("resources/read", serde_json::json!({ "uri": uri }))?;
            return Ok(serde_json::to_string_pretty(&res).unwrap_or_else(|_| res.to_string()));
        }
        if prefixed == "mcp_get_prompt" {
            let srv = args
                .get("server")
                .and_then(|v| v.as_str())
                .ok_or("missing `server`")?;
            let pname = args
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or("missing `name`")?;
            let pargs = args
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            let conn = self
                .servers
                .get_mut(srv)
                .ok_or_else(|| format!("unknown MCP server `{srv}`"))?;
            let res = conn.request(
                "prompts/get",
                serde_json::json!({ "name": pname, "arguments": pargs }),
            )?;
            return Ok(serde_json::to_string_pretty(&res).unwrap_or_else(|_| res.to_string()));
        }
        self.call_tool_direct(prefixed, args)
    }

    fn call_tool_direct(
        &mut self,
        prefixed: &str,
        args: &serde_json::Value,
    ) -> Result<String, String> {
        let (srv, raw_name) = self
            .tool_map
            .get(prefixed)
            .cloned()
            .ok_or_else(|| format!("unknown MCP tool: {prefixed}"))?;
        let conn = self
            .servers
            .get_mut(&srv)
            .ok_or_else(|| format!("MCP server `{srv}` disconnected"))?;
        let res = conn.request(
            "tools/call",
            serde_json::json!({ "name": raw_name, "arguments": args }),
        )?;
        Ok(serde_json::to_string_pretty(&res).unwrap_or_else(|_| res.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stdio_mcp_enforces_request_timeout() {
        let start = Instant::now();
        let err = StdioConn::spawn(
            "bash",
            &["-c".into(), "sleep 10".into()],
            &BTreeMap::new(),
            Duration::from_millis(250),
        )
        .unwrap_err();
        assert!(
            err.contains("timed out"),
            "expected timeout error, got: {err}"
        );
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn parses_streamable_http_json_and_sse_responses() {
        let json_body = r#"{"jsonrpc":"2.0","id":7,"result":{"tools":[{"name":"ping"}]}}"#;
        let v1 = parse_mcp_http_response(json_body, 7).unwrap();
        assert_eq!(
            v1.pointer("/tools/0/name").and_then(|v| v.as_str()),
            Some("ping")
        );

        let sse_body = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\nevent: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"pong\"}]}}\n";
        let v2 = parse_mcp_http_response(sse_body, 7).unwrap();
        assert_eq!(
            v2.pointer("/content/0/text").and_then(|v| v.as_str()),
            Some("pong")
        );
    }
}
