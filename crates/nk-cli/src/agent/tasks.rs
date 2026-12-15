//! Shared in-session task / checklist state (`todo_read`, `todo_write`, `/tasks`) accessible
//! to both the main agent and subagents for structured multi-step progress tracking.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskItem {
    pub id: String,
    pub content: String,
    /// `"pending"` | `"in_progress"` | `"completed"` | `"cancelled"`
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
}

#[derive(Debug, Default, Clone)]
pub struct TaskList {
    items: Vec<TaskItem>,
}

impl TaskList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn items(&self) -> &[TaskItem] {
        &self.items
    }

    /// Replace or upsert items from a `todo_write` JSON payload.
    /// If `merge` is true, upserts by `id`; otherwise replaces the entire list.
    pub fn apply_update(
        &mut self,
        raw_items: &[serde_json::Value],
        merge: bool,
        default_owner: Option<&str>,
    ) -> Result<(String, String), String> {
        let mut parsed = Vec::with_capacity(raw_items.len());
        for (idx, v) in raw_items.iter().enumerate() {
            let content = v
                .get("content")
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("task item #{idx} missing non-empty `content`"))?
                .to_string();
            let id = v
                .get("id")
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("t{}", idx + 1));
            let raw_status = v
                .get("status")
                .and_then(|x| x.as_str())
                .unwrap_or("pending")
                .trim()
                .to_ascii_lowercase();
            let status = match raw_status.as_str() {
                "pending" | "todo" | "open" => "pending",
                "in_progress" | "active" | "working" | "doing" => "in_progress",
                "completed" | "done" => "completed",
                "cancelled" | "canceled" | "skipped" => "cancelled",
                other => {
                    return Err(format!(
                        "invalid task status `{other}` (use pending|in_progress|completed|cancelled)"
                    ));
                }
            }
            .to_string();
            let owner = v
                .get("owner")
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| default_owner.map(str::to_string));
            parsed.push(TaskItem {
                id,
                content,
                status,
                owner,
            });
        }

        if merge {
            for item in parsed {
                if let Some(existing) = self.items.iter_mut().find(|e| e.id == item.id) {
                    *existing = item;
                } else {
                    self.items.push(item);
                }
            }
        } else {
            self.items = parsed;
        }
        Ok(self.format_report())
    }

    pub fn format_report(&self) -> (String, String) {
        if self.items.is_empty() {
            return ("0 tasks".into(), "Task list is empty.".into());
        }
        let total = self.items.len();
        let done = self
            .items
            .iter()
            .filter(|t| t.status == "completed")
            .count();
        let active = self
            .items
            .iter()
            .filter(|t| t.status == "in_progress")
            .count();
        let mut lines = Vec::with_capacity(total + 1);
        lines.push(format!("[tasks {done}/{total} done, {active} in_progress]"));
        for t in &self.items {
            let box_mark = match t.status.as_str() {
                "completed" => "[x]",
                "in_progress" => "[~]",
                "cancelled" => "[-]",
                _ => "[ ]",
            };
            let owner_tag = t
                .owner
                .as_deref()
                .map(|o| format!(" (@{o})"))
                .unwrap_or_default();
            lines.push(format!("{box_mark} {}: {}{}", t.id, t.content, owner_tag));
        }
        (format!("{done}/{total} done"), lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_list_replace_and_merge_updates_work() {
        let mut tl = TaskList::new();
        let (sum, body) = tl
            .apply_update(
                &[
                    serde_json::json!({"id": "1", "content": "Inspect code", "status": "completed"}),
                    serde_json::json!({"id": "2", "content": "Add tests", "status": "in_progress"}),
                ],
                false,
                Some("main"),
            )
            .unwrap();
        assert_eq!(sum, "1/2 done");
        assert!(body.contains("[x] 1: Inspect code (@main)"));
        assert!(body.contains("[~] 2: Add tests (@main)"));

        let (sum2, body2) = tl
            .apply_update(
                &[serde_json::json!({"id": "2", "content": "Add tests", "status": "done", "owner": "worker"})],
                true,
                None,
            )
            .unwrap();
        assert_eq!(sum2, "2/2 done");
        assert!(body2.contains("[x] 2: Add tests (@worker)"));
    }
}
