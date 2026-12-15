//! Progressive-disclosure `SKILL.md` discovery, scaffolding, and on-demand loader.
//!
//! Compatible with both `.nk/skills/<name>/SKILL.md` and Antigravity `.agents/skills/<name>/SKILL.md`.
//! To minimize token usage, ONLY `name + 1-line description` (~15–20 tok/skill) is injected into
//! the system prompt catalog; full instructions are loaded on-demand via `load_skill(name)` or `/skill <name>`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::config::{nk_home_dir, user_home_dir};

fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Some(home) = user_home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(trimmed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillScope {
    Workspace,
    Global,
}

impl SkillScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::Workspace => "workspace",
            Self::Global => "global",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SkillMeta {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub scope: SkillScope,
    pub approx_tokens: usize,
}

/// Parse simple YAML frontmatter (`---\n...\n---`) into `(key -> value)` + markdown body.
/// Supports quoted strings and `>-` / `>` / `|` folded block scalars with zero external crates.
pub fn parse_frontmatter(raw: &str) -> (Vec<(String, String)>, &str) {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let Some(rest) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
    else {
        return (Vec::new(), trimmed);
    };
    let Some((fm_block, body)) = rest
        .split_once("\n---\n")
        .or_else(|| rest.split_once("\r\n---\r\n"))
        .or_else(|| rest.split_once("\n---"))
    else {
        return (Vec::new(), trimmed);
    };

    let mut pairs: Vec<(String, String)> = Vec::new();
    let lines: Vec<&str> = fm_block.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        let is_indented = line.starts_with(' ') || line.starts_with('\t');
        if is_indented || line.trim().is_empty() || line.trim_start().starts_with('#') {
            idx += 1;
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once(':') else {
            idx += 1;
            continue;
        };
        let key = k_raw.trim().to_ascii_lowercase();
        let val_inline = v_raw.trim();
        if matches!(val_inline, ">" | ">-" | "|" | "|-") {
            let mut folded = Vec::new();
            idx += 1;
            while idx < lines.len() {
                let nxt = lines[idx];
                if nxt.trim().is_empty() {
                    idx += 1;
                    continue;
                }
                if nxt.starts_with(' ') || nxt.starts_with('\t') {
                    folded.push(nxt.trim());
                    idx += 1;
                } else {
                    break;
                }
            }
            pairs.push((key, folded.join(" ")));
            continue;
        }
        let unquoted = val_inline
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        pairs.push((key, unquoted));
        idx += 1;
    }
    (pairs, body.trim_start_matches(['\r', '\n']))
}

/// Discover skills across workspace (`.nk/skills`, `.agents/skills`, `.claude/skills`,
/// `.gemini/skills`, walking up to git root) and global (`~/.nk/skills`, `~/.agents/skills`,
/// `~/.claude/skills`, `~/.gemini/skills`, `~/.gemini/antigravity/skills` + optional `extra_dirs`).
/// Higher-priority workspace skills win on name collisions.
pub fn discover_skills(workspace: &Path, extra_dirs: &[String]) -> Vec<SkillMeta> {
    let mut roots: Vec<(PathBuf, SkillScope)> = Vec::new();

    // Walk from `workspace` up to repository root (`.git`) so running `nk` inside a subdirectory
    // still discovers repo-root skills!
    let mut cur_opt = workspace
        .canonicalize()
        .ok()
        .or_else(|| Some(workspace.to_path_buf()));
    let mut depth = 0usize;
    while let Some(cur) = cur_opt {
        roots.push((cur.join(".nk").join("skills"), SkillScope::Workspace));
        roots.push((cur.join(".agents").join("skills"), SkillScope::Workspace));
        roots.push((cur.join(".claude").join("skills"), SkillScope::Workspace));
        roots.push((cur.join(".gemini").join("skills"), SkillScope::Workspace));
        if cur.join(".git").exists() || depth >= 6 {
            break;
        }
        cur_opt = cur.parent().map(Path::to_path_buf);
        depth += 1;
    }

    roots.push((nk_home_dir().join("skills"), SkillScope::Global));
    if let Some(home) = user_home_dir() {
        roots.push((home.join(".agents").join("skills"), SkillScope::Global));
        roots.push((home.join(".claude").join("skills"), SkillScope::Global));
        roots.push((home.join(".gemini").join("skills"), SkillScope::Global));
        roots.push((
            home.join(".gemini").join("config").join("skills"),
            SkillScope::Global,
        ));
        roots.push((
            home.join(".gemini").join("antigravity").join("skills"),
            SkillScope::Global,
        ));
    }
    for extra in extra_dirs {
        if !extra.trim().is_empty() {
            roots.push((expand_tilde(extra), SkillScope::Global));
        }
    }

    let mut seen_canon = BTreeSet::new();
    let mut seen_names = BTreeSet::new();
    let mut out = Vec::new();

    for (dir, scope) in roots {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let skill_dir = entry.path();
            if !skill_dir.is_dir() {
                continue;
            }
            let md_path = skill_dir.join("SKILL.md");
            if !md_path.is_file() {
                continue;
            }
            if let Ok(canon) = md_path.canonicalize()
                && !seen_canon.insert(canon)
            {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&md_path) else {
                continue;
            };
            let (fm, _body) = parse_frontmatter(&raw);
            let fallback_name = skill_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("skill")
                .to_string();
            let name = fm
                .iter()
                .find(|(k, _)| k == "name")
                .map(|(_, v)| v.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or(fallback_name);
            let name_key = name.to_ascii_lowercase();
            if !seen_names.insert(name_key) {
                continue;
            }
            let desc = fm
                .iter()
                .find(|(k, _)| k == "description")
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| "On-demand workflow skill.".to_string());
            let short_desc: String = if desc.chars().count() > 180 {
                let h: String = desc.chars().take(179).collect();
                format!("{h}…")
            } else {
                desc
            };
            out.push(SkillMeta {
                name,
                description: short_desc,
                path: md_path,
                scope,
                approx_tokens: (raw.len() / 3).max(1),
            });
        }
    }

    out
}

/// Build the ultra-compact progressive-disclosure `<available_skills>` block for `messages[0]`.
/// Costs only ~18 tokens per skill instead of thousands of tokens of eager `SKILL.md` bodies!
pub fn format_skills_index(skills: &[SkillMeta]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    const MAX_INDEXED: usize = 96;
    let mut lines = Vec::with_capacity(skills.len().min(MAX_INDEXED) + 3);
    lines.push(
        "<available_skills note=\"Progressive disclosure: call `load_skill(name)` ONLY when a skill directly matches the task (also accepts a direct SKILL.md path)\">"
            .to_string(),
    );
    for s in skills.iter().take(MAX_INDEXED) {
        lines.push(format!("- {}: {}", s.name, s.description));
    }
    if skills.len() > MAX_INDEXED {
        lines.push(format!(
            "- ... (+{} more skill(s) available; pass exact name or SKILL.md path to `load_skill`)",
            skills.len() - MAX_INDEXED
        ));
    }
    lines.push("</available_skills>".to_string());
    lines.join("\n")
}

/// Load full `SKILL.md` instructions + list any bundled `scripts/` or `references/` assets on demand.
#[allow(dead_code)]
pub fn load_skill_body(
    skills: &[SkillMeta],
    requested_name: &str,
    max_chars: usize,
) -> Result<(String, String), String> {
    load_skill_body_in_workspace(None, skills, requested_name, max_chars)
}

/// Like `load_skill_body`, but also resolves a direct relative/tilde path to a `SKILL.md` file
/// or directory containing `SKILL.md` when the skill wasn't in the startup catalog.
pub fn load_skill_body_in_workspace(
    workspace: Option<&Path>,
    skills: &[SkillMeta],
    requested_name: &str,
    max_chars: usize,
) -> Result<(String, String), String> {
    let trimmed = requested_name.trim();
    let needle = trimmed.to_ascii_lowercase();
    if needle.is_empty() {
        return Err("missing skill `name`".into());
    }

    let direct_path = resolve_direct_skill_path(workspace, trimmed);
    let (found_name, md_path) = if let Some(found) = skills
        .iter()
        .find(|s| s.name.to_ascii_lowercase() == needle)
        .or_else(|| {
            skills
                .iter()
                .find(|s| s.name.to_ascii_lowercase().contains(&needle))
        }) {
        (found.name.clone(), found.path.clone())
    } else if let Some(p) = direct_path {
        let raw_peek = fs::read_to_string(&p).unwrap_or_default();
        let (fm, _) = parse_frontmatter(&raw_peek);
        let fallback = p
            .parent()
            .and_then(|d| d.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("skill")
            .to_string();
        let name = fm
            .iter()
            .find(|(k, _)| k == "name")
            .map(|(_, v)| v.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback);
        (name, p)
    } else {
        let names: Vec<&str> = skills.iter().take(48).map(|s| s.name.as_str()).collect();
        return Err(format!(
            "skill `{requested_name}` not found (available: {}{}; or pass a path to SKILL.md)",
            if names.is_empty() {
                "none".to_string()
            } else {
                names.join(", ")
            },
            if skills.len() > 48 {
                format!(", ... +{} more", skills.len() - 48)
            } else {
                String::new()
            }
        ));
    };

    let raw = fs::read_to_string(&md_path).map_err(|e| e.to_string())?;
    let (_, body) = parse_frontmatter(&raw);
    let cap = max_chars.clamp(1200, 24_000);
    let clipped: String = if body.chars().count() > cap {
        let h: String = body.chars().take(cap).collect();
        format!("{h}\n...[SKILL.md truncated at {cap} chars]")
    } else {
        body.to_string()
    };

    let mut extras = Vec::new();
    if let Some(skill_dir) = md_path.parent() {
        for sub in ["scripts", "references"] {
            let sd = skill_dir.join(sub);
            if let Ok(rd) = fs::read_dir(&sd) {
                for e in rd.flatten().take(12) {
                    extras.push(e.path().display().to_string());
                }
            }
        }
    }
    let extra_block = if extras.is_empty() {
        String::new()
    } else {
        format!("\n\nBundled skill files:\n- {}", extras.join("\n- "))
    };

    let full = format!(
        "<skill name=\"{}\" path=\"{}\">\n{}{}\n</skill>",
        found_name,
        md_path.display(),
        clipped.trim(),
        extra_block
    );
    Ok((format!("{} (~{} tok)", found_name, full.len() / 3), full))
}

fn resolve_direct_skill_path(workspace: Option<&Path>, raw: &str) -> Option<PathBuf> {
    if !(raw.contains('/') || raw.contains('\\') || raw.ends_with(".md")) {
        return None;
    }
    let expanded = expand_tilde(raw);
    let candidate = if expanded.is_absolute() {
        expanded
    } else if let Some(ws) = workspace {
        ws.join(expanded)
    } else {
        expanded
    };
    if candidate.is_file() {
        return Some(candidate);
    }
    if candidate.is_dir() {
        let md = candidate.join("SKILL.md");
        if md.is_file() {
            return Some(md);
        }
    }
    None
}

/// Scaffold `.nk/skills/<name>/SKILL.md` when the user runs `/skill new <name> [description]`.
pub fn scaffold_skill(
    workspace: &Path,
    raw_name: &str,
    desc: Option<&str>,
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
        return Err("invalid skill name".into());
    }
    let dir = workspace.join(".nk").join("skills").join(name);
    let md_path = dir.join("SKILL.md");
    if md_path.exists() {
        return Err(format!(
            "skill `{}` already exists at {}",
            name,
            md_path.display()
        ));
    }
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let d = desc
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Describe when the agent should load and follow this skill.");
    let content = format!(
        "---\nname: {name}\ndescription: \"{d}\"\n---\n\n\
         # {name}\n\n\
         ## When to Use\n\
         - {d}\n\n\
         ## Procedure\n\
         1. Inspect relevant workspace files first.\n\
         2. Follow project verification steps.\n"
    );
    fs::write(&md_path, content).map_err(|e| e.to_string())?;
    Ok(md_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_progressive_skills_and_loads_on_demand() {
        let dir = std::env::temp_dir().join(format!("nk_skills_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let sdir = dir.join(".agents/skills/cuda-opt");
        fs::create_dir_all(sdir.join("scripts")).unwrap();
        fs::write(sdir.join("scripts/check.py"), "print('ok')\n").unwrap();
        fs::write(
            sdir.join("SKILL.md"),
            "---\nname: cuda-opt\ndescription: >-\n  Optimize Blackwell sm_120\n  warp reductions.\n---\n\n# CUDA Guide\nUse __shfl_down_sync.\n",
        )
        .unwrap();

        let skills = discover_skills(&dir, &[]);
        let cuda = skills
            .iter()
            .find(|s| s.name == "cuda-opt")
            .expect("should discover workspace cuda-opt skill");
        assert_eq!(cuda.scope, SkillScope::Workspace);
        assert_eq!(
            cuda.description,
            "Optimize Blackwell sm_120 warp reductions."
        );

        let index = format_skills_index(&skills);
        assert!(index.contains("- cuda-opt: Optimize Blackwell"));
        assert!(
            !index.contains("__shfl_down_sync"),
            "progressive index must NOT inline full body!"
        );

        let (_, loaded) = load_skill_body(&skills, "cuda-opt", 6000).unwrap();
        assert!(loaded.contains("__shfl_down_sync"));
        assert!(loaded.contains("check.py"));

        // Direct path loading even when catalog is empty
        let (_, direct) =
            load_skill_body_in_workspace(Some(&dir), &[], ".agents/skills/cuda-opt", 6000).unwrap();
        assert!(direct.contains("__shfl_down_sync"));

        let created = scaffold_skill(&dir, "my-runbook", Some("Deploy check")).unwrap();
        assert!(created.is_file());

        let _ = fs::remove_dir_all(&dir);
    }
}
