//! Managed background & interactive shell processes (`run_command(background=true)` + `manage_process`).
//!
//! Spawns commands in their own Unix process group with piped `stdin`, `stdout`, and `stderr`,
//! drains output asynchronously into bounded ring buffers, supports incremental `read`,
//! interactive `write` to stdin, `list`, and `stop`, and cleans up all child process groups on `Drop`.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

const MAX_BUFFER_BYTES: usize = 512 * 1024;

#[derive(Debug)]
struct ManagedProcess {
    id: String,
    pid: u32,
    command: String,
    cwd: String,
    started_at: Instant,
    child: Child,
    stdin: Option<ChildStdin>,
    output: Arc<Mutex<Vec<u8>>>,
    read_cursor: usize,
    exit_code: Option<i32>,
}

impl ManagedProcess {
    fn refresh_status(&mut self) {
        if self.exit_code.is_some() {
            return;
        }
        if let Ok(Some(st)) = self.child.try_wait() {
            self.exit_code = Some(st.code().unwrap_or(-1));
        }
    }

    fn kill_group(&mut self) {
        #[cfg(unix)]
        {
            if self.pid > 0 {
                // SAFETY: sending SIGTERM/SIGKILL to the process group we spawned via `process_group(0)`.
                unsafe {
                    let _ = kill(-(self.pid as i32), 15);
                    std::thread::sleep(Duration::from_millis(25));
                    let _ = kill(-(self.pid as i32), 9);
                }
            }
        }
        let _ = self.child.kill();
        if let Ok(st) = self.child.wait() {
            self.exit_code = Some(st.code().unwrap_or(-1));
        }
    }
}

#[derive(Debug, Default)]
pub struct ProcessManager {
    next_id: u64,
    procs: BTreeMap<String, ManagedProcess>,
}

impl Drop for ProcessManager {
    fn drop(&mut self) {
        for proc in self.procs.values_mut() {
            proc.refresh_status();
            if proc.exit_code.is_none() {
                proc.kill_group();
            }
        }
    }
}

impl ProcessManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start(&mut self, cwd: &Path, cmd_str: &str) -> Result<(String, String), String> {
        let mut command = Command::new("bash");
        command
            .args(["-lc", cmd_str])
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        command.process_group(0);

        let mut child = command
            .spawn()
            .map_err(|e| format!("failed to spawn: {e}"))?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let shared_out = Arc::new(Mutex::new(Vec::<u8>::new()));
        spawn_pipe_drainer(stdout, Arc::clone(&shared_out));
        spawn_pipe_drainer_err(stderr, Arc::clone(&shared_out));

        self.next_id += 1;
        let id = format!("bg_{}", self.next_id);
        let mp = ManagedProcess {
            id: id.clone(),
            pid,
            command: cmd_str.to_string(),
            cwd: cwd.display().to_string(),
            started_at: Instant::now(),
            child,
            stdin,
            output: shared_out,
            read_cursor: 0,
            exit_code: None,
        };
        self.procs.insert(id.clone(), mp);

        let summary = format!("started {id} (pid:{pid})");
        let body = format!(
            "Started background process `{id}` (pid={pid}) in `{}`.\nCommand: {cmd_str}\nUse `manage_process(action=\"read\", process_id=\"{id}\")` to inspect output, `action=\"write\"` to send stdin, or `action=\"stop\"` to terminate.",
            cwd.display()
        );
        Ok((summary, body))
    }

    pub fn list(&mut self) -> (String, String) {
        if self.procs.is_empty() {
            return (
                "0 processes".into(),
                "No managed background processes in this session.".into(),
            );
        }
        let mut lines = Vec::new();
        let mut running = 0usize;
        for p in self.procs.values_mut() {
            p.refresh_status();
            let status = match p.exit_code {
                None => {
                    running += 1;
                    "running".to_string()
                }
                Some(code) => format!("exited({code})"),
            };
            let elapsed = p.started_at.elapsed().as_secs();
            let buf_len = p.output.lock().map(|b| b.len()).unwrap_or(0);
            let unread = buf_len.saturating_sub(p.read_cursor);
            let cmd_preview: String = p.command.chars().take(60).collect();
            lines.push(format!(
                "- {} pid={} [{}] {}s · {}B unread · cwd={} · `{}`",
                p.id, p.pid, status, elapsed, unread, p.cwd, cmd_preview
            ));
        }
        (
            format!("{} total ({running} running)", self.procs.len()),
            lines.join("\n"),
        )
    }

    pub fn read(
        &mut self,
        id: &str,
        wait_ms: u64,
        from_start: bool,
        max_chars: usize,
    ) -> Result<(String, String), String> {
        if wait_ms > 0 {
            std::thread::sleep(Duration::from_millis(wait_ms.min(10_000)));
        }
        let p = self
            .procs
            .get_mut(id)
            .ok_or_else(|| format!("unknown background process `{id}`"))?;
        p.refresh_status();
        let bytes = p
            .output
            .lock()
            .map(|b| {
                let start = if from_start {
                    0
                } else {
                    p.read_cursor.min(b.len())
                };
                let slice = b[start..].to_vec();
                p.read_cursor = b.len();
                slice
            })
            .unwrap_or_default();

        let status = match p.exit_code {
            None => "running".to_string(),
            Some(code) => format!("exited({code})"),
        };
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        let cap = max_chars.max(1200);
        if text.chars().count() > cap {
            text = text.chars().take(cap).collect();
            text.push_str("\n...[truncated]");
        }
        let summary = format!("{id} [{status}] ({}B)", bytes.len());
        let body = if text.is_empty() {
            format!(
                "[process {id} pid={} status={status}]\n(no new output)",
                p.pid
            )
        } else {
            format!("[process {id} pid={} status={status}]\n{text}", p.pid)
        };
        Ok((summary, body))
    }

    pub fn write_stdin(&mut self, id: &str, input: &str) -> Result<(String, String), String> {
        let p = self
            .procs
            .get_mut(id)
            .ok_or_else(|| format!("unknown background process `{id}`"))?;
        p.refresh_status();
        if let Some(code) = p.exit_code {
            return Err(format!("process `{id}` already exited with code {code}"));
        }
        let stdin = p
            .stdin
            .as_mut()
            .ok_or_else(|| format!("stdin closed for process `{id}`"))?;
        stdin
            .write_all(input.as_bytes())
            .map_err(|e| format!("failed writing stdin to `{id}`: {e}"))?;
        stdin
            .flush()
            .map_err(|e| format!("failed flushing stdin for `{id}`: {e}"))?;
        Ok((
            format!("wrote {}B to {id}", input.len()),
            format!("Sent {} byte(s) to stdin of `{id}`.", input.len()),
        ))
    }

    pub fn stop(&mut self, id: &str) -> Result<(String, String), String> {
        let p = self
            .procs
            .get_mut(id)
            .ok_or_else(|| format!("unknown background process `{id}`"))?;
        p.refresh_status();
        if p.exit_code.is_none() {
            p.kill_group();
        }
        let code = p.exit_code.unwrap_or(-1);
        Ok((
            format!("stopped {id} (exit {code})"),
            format!(
                "Stopped background process `{id}` (pid={}, exit={code}).",
                p.pid
            ),
        ))
    }
}

fn append_bounded(buf: &Arc<Mutex<Vec<u8>>>, chunk: &[u8]) {
    if let Ok(mut guard) = buf.lock() {
        if guard.len() + chunk.len() > MAX_BUFFER_BYTES {
            let overflow = (guard.len() + chunk.len()) - MAX_BUFFER_BYTES;
            let drain_n = overflow.min(guard.len());
            guard.drain(..drain_n);
        }
        let keep = chunk.len().min(MAX_BUFFER_BYTES);
        guard.extend_from_slice(&chunk[chunk.len() - keep..]);
    }
}

fn spawn_pipe_drainer(pipe: Option<std::process::ChildStdout>, out: Arc<Mutex<Vec<u8>>>) {
    if let Some(mut p) = pipe {
        std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n) = p.read(&mut buf) {
                if n == 0 {
                    break;
                }
                append_bounded(&out, &buf[..n]);
            }
        });
    }
}

fn spawn_pipe_drainer_err(pipe: Option<std::process::ChildStderr>, out: Arc<Mutex<Vec<u8>>>) {
    if let Some(mut p) = pipe {
        std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n) = p.read(&mut buf) {
                if n == 0 {
                    break;
                }
                append_bounded(&out, &buf[..n]);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_process_start_write_read_and_stop_work() {
        let mut mgr = ProcessManager::new();
        let cwd = std::env::temp_dir();
        let (sum, _) = mgr
            .start(
                &cwd,
                "while IFS= read -r line; do echo \"ECHO:$line\"; done",
            )
            .unwrap();
        assert!(sum.contains("bg_1"));
        mgr.write_stdin("bg_1", "hello-nk\n").unwrap();
        let mut combined = String::new();
        for _ in 0..60 {
            let (_, out) = mgr.read("bg_1", 50, false, 4000).unwrap();
            combined.push_str(&out);
            if combined.contains("ECHO:hello-nk") {
                break;
            }
        }
        assert!(combined.contains("ECHO:hello-nk"), "got: {combined}");
        let (ls_sum, ls_body) = mgr.list();
        assert!(ls_sum.contains("1 running"));
        assert!(ls_body.contains("bg_1"));
        let (stop_sum, _) = mgr.stop("bg_1").unwrap();
        assert!(stop_sum.contains("stopped bg_1"));
    }
}
