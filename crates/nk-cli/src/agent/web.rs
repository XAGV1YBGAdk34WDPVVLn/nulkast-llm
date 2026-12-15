//! Built-in async web tools (`web_fetch` and `search_web`) using `reqwest` + `rustls-tls`.
//! No API keys required; strips HTML/script/style boilerplate into clean, token-lean text.

use std::time::Duration;

fn build_http_client(timeout_secs: u64) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(timeout_secs.clamp(5, 60)))
        .redirect(reqwest::redirect::Policy::limited(8))
        .user_agent("Mozilla/5.0 (compatible; NulKast-CLI/1.2; +https://nulkast.io)")
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))
}

/// Fetch an HTTP(S) URL and convert HTML responses into clean readable text.
pub async fn web_fetch(
    url: &str,
    max_chars: usize,
    timeout_secs: u64,
) -> Result<(String, String), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err("web_fetch requires an `http://` or `https://` URL".into());
    }
    let client = build_http_client(timeout_secs)?;
    let resp = client
        .get(trimmed)
        .header(
            "Accept",
            "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5",
        )
        .send()
        .await
        .map_err(|e| format!("HTTP request failed: {e}"))?;

    let status = resp.status();
    let final_url = resp.url().to_string();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("failed reading response body: {e}"))?;
    const MAX_RAW_BYTES: usize = 2 * 1024 * 1024;
    let slice = if bytes.len() > MAX_RAW_BYTES {
        &bytes[..MAX_RAW_BYTES]
    } else {
        &bytes[..]
    };
    let raw = String::from_utf8_lossy(slice);

    let (title, cleaned) = if content_type.contains("html") || raw.trim_start().starts_with('<') {
        (extract_html_title(&raw), html_to_text(&raw))
    } else {
        (None, raw.into_owned())
    };

    let cap = max_chars.clamp(1200, 32_000);
    let body = if cleaned.chars().count() > cap {
        let head: String = cleaned.chars().take(cap).collect();
        format!("{head}\n...[web_fetch truncated at {cap} chars]")
    } else {
        cleaned
    };

    let mut out = format!("[web_fetch {} {}]\n", status.as_u16(), final_url);
    if let Some(ref t) = title
        && !t.is_empty()
    {
        out.push_str(&format!("Title: {t}\n"));
    }
    out.push('\n');
    out.push_str(&body);
    let summary = format!("{} ({} chars)", status.as_u16(), body.len());
    Ok((summary, out))
}

/// Search the web via DuckDuckGo HTML endpoint (zero API keys) with instant-answer fallback.
pub async fn search_web(query: &str, max_results: usize) -> Result<(String, String), String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("missing `query` for search_web".into());
    }
    let limit = max_results.clamp(1, 15);
    let client = build_http_client(20)?;

    let encoded = url_encode(q);
    let html_url = format!("https://html.duckduckgo.com/html/?q={encoded}");
    let mut results = Vec::new();

    if let Ok(resp) = client
        .get(&html_url)
        .header("Accept", "text/html,application/xhtml+xml")
        .header("Accept-Language", "en-US,en;q=0.9")
        .send()
        .await
        && resp.status().is_success()
        && let Ok(body) = resp.text().await
    {
        results = parse_ddg_html_results(&body, limit);
    }

    // Fallback: DuckDuckGo Instant Answer JSON API if HTML returned 0 results (e.g. bot challenge)
    if results.is_empty() {
        let api_url = format!(
            "https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
        );
        if let Ok(resp) = client.get(&api_url).send().await
            && let Ok(doc) = resp.json::<serde_json::Value>().await
        {
            if let Some(abs) = doc.get("AbstractText").and_then(|v| v.as_str())
                && !abs.trim().is_empty()
            {
                let heading = doc
                    .get("Heading")
                    .and_then(|v| v.as_str())
                    .unwrap_or(q)
                    .to_string();
                let u = doc
                    .get("AbstractURL")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                results.push(SearchResult {
                    title: heading,
                    url: u,
                    snippet: abs.trim().to_string(),
                });
            }
            if let Some(topics) = doc.get("RelatedTopics").and_then(|v| v.as_array()) {
                for item in topics {
                    if results.len() >= limit {
                        break;
                    }
                    if let (Some(text), Some(u)) = (
                        item.get("Text").and_then(|v| v.as_str()),
                        item.get("FirstURL").and_then(|v| v.as_str()),
                    ) {
                        results.push(SearchResult {
                            title: text.chars().take(90).collect(),
                            url: u.to_string(),
                            snippet: text.to_string(),
                        });
                    }
                }
            }
        }
    }

    if results.is_empty() {
        return Ok((
            "0 results".into(),
            format!(
                "No web search results returned for `{q}`. Try `web_fetch` on a known URL or refine the query."
            ),
        ));
    }

    let mut out = format!("[search_web {:?} ({} result(s))]\n", q, results.len());
    for (idx, r) in results.iter().enumerate() {
        out.push_str(&format!("{}. {}\n", idx + 1, r.title));
        if !r.url.is_empty() {
            out.push_str(&format!("   {}\n", r.url));
        }
        if !r.snippet.is_empty() {
            out.push_str(&format!("   {}\n", r.snippet));
        }
    }
    Ok((format!("{} result(s)", results.len()), out))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            other => {
                out.push('%');
                out.push(
                    char::from_digit(((other >> 4) & 0xF) as u32, 16)
                        .unwrap_or('0')
                        .to_ascii_uppercase(),
                );
                out.push(
                    char::from_digit((other & 0xF) as u32, 16)
                        .unwrap_or('0')
                        .to_ascii_uppercase(),
                );
            }
        }
    }
    out
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex_str, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn decode_html_entities(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&#x2F;", "/")
}

pub fn extract_html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let after_open = html[start..].find('>')? + start + 1;
    let end = lower[after_open..].find("</title>")? + after_open;
    let title = decode_html_entities(html[after_open..end].trim())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if title.is_empty() { None } else { Some(title) }
}

/// Strip `<script>`, `<style>`, `<noscript>`, HTML comments, and tags into clean readable text.
pub fn html_to_text(html: &str) -> String {
    let bytes = html.as_bytes();
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len() / 2);
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Skip HTML comments
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                } else {
                    break;
                }
            }
            // Skip <script>, <style>, <noscript>, <svg> blocks completely
            let mut skipped_block = false;
            for tag in ["<script", "<style", "<noscript", "<svg"] {
                if lower[i..].starts_with(tag) {
                    let close = format!("</{}", &tag[1..]);
                    if let Some(end) = lower[i..].find(&close) {
                        let after_close = i + end + close.len();
                        if let Some(gt) = html[after_close..].find('>') {
                            i = after_close + gt + 1;
                        } else {
                            i = after_close;
                        }
                    } else {
                        i = bytes.len();
                    }
                    skipped_block = true;
                    break;
                }
            }
            if skipped_block {
                continue;
            }

            // Convert block-level tags to newlines for readability
            let rest_lower = &lower[i..];
            let is_block = rest_lower.starts_with("<p")
                || rest_lower.starts_with("</p")
                || rest_lower.starts_with("<br")
                || rest_lower.starts_with("<div")
                || rest_lower.starts_with("</div")
                || rest_lower.starts_with("<li")
                || rest_lower.starts_with("<tr")
                || rest_lower.starts_with("<h1")
                || rest_lower.starts_with("<h2")
                || rest_lower.starts_with("<h3")
                || rest_lower.starts_with("<h4")
                || rest_lower.starts_with("</h")
                || rest_lower.starts_with("<pre")
                || rest_lower.starts_with("</pre");
            if is_block && !out.ends_with('\n') {
                out.push('\n');
            }
            if let Some(gt) = html[i..].find('>') {
                i += gt + 1;
            } else {
                break;
            }
            continue;
        }
        // Append next UTF-8 char
        if let Some(ch) = html[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    let decoded = decode_html_entities(&out);
    let mut lines = Vec::new();
    let mut prev_blank = true;
    for raw_ln in decoded.lines() {
        let collapsed: String = raw_ln.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            if !prev_blank {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(collapsed);
            prev_blank = false;
        }
    }
    lines.join("\n").trim().to_string()
}

/// Extract organic results from DuckDuckGo's HTML response.
pub fn parse_ddg_html_results(html: &str, limit: usize) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let marker = "class=\"result__a\"";

    while out.len() < limit {
        let Some(found) = html[pos..].find(marker) else {
            break;
        };
        let tag_start = html[..pos + found].rfind('<').unwrap_or(pos + found);
        let Some(gt_rel) = html[pos + found..].find('>') else {
            break;
        };
        let open_end = pos + found + gt_rel + 1;
        let open_tag = &html[tag_start..open_end];

        let raw_href = extract_attr(open_tag, "href").unwrap_or_default();
        let url = unwrap_ddg_redirect(&decode_html_entities(&raw_href));

        let Some(close_a) = html[open_end..].find("</a>") else {
            pos = open_end;
            continue;
        };
        let title = html_to_text(&html[open_end..open_end + close_a])
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");

        // Search ahead (within this result card) for `result__snippet`
        let next_card_end = html[open_end + close_a..]
            .find(marker)
            .map(|o| open_end + close_a + o)
            .unwrap_or(html.len());
        let card = &html[open_end + close_a..next_card_end];
        let snippet = if let Some(sidx) = card.find("result__snippet") {
            if let Some(sgt) = card[sidx..].find('>') {
                let sstart = sidx + sgt + 1;
                let send = card[sstart..]
                    .find("</a>")
                    .or_else(|| card[sstart..].find("</span>"))
                    .or_else(|| card[sstart..].find("</div>"))
                    .unwrap_or(card.len() - sstart);
                html_to_text(&card[sstart..sstart + send])
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        if !title.is_empty() && !url.is_empty() && !url.starts_with("/y.js") {
            out.push(SearchResult {
                title,
                url,
                snippet,
            });
        }
        pos = open_end + close_a + 4;
    }
    out
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_string())
}

fn unwrap_ddg_redirect(href: &str) -> String {
    if let Some(idx) = href.find("uddg=") {
        let rest = &href[idx + 5..];
        let end = rest.find('&').unwrap_or(rest.len());
        return url_decode(&rest[..end]);
    }
    if href.starts_with("//") {
        return format!("https:{href}");
    }
    href.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_to_text_strips_scripts_styles_and_decodes_entities() {
        let html = r#"<html><head><title>Rust &amp; Friends</title><style>body{color:red}</style></head>
            <body><script>alert("hi")</script><h1>Hello &lt;World&gt;</h1><p>Line 1<br/>Line 2</p></body></html>"#;
        assert_eq!(extract_html_title(html).as_deref(), Some("Rust & Friends"));
        let txt = html_to_text(html);
        assert!(txt.contains("Hello <World>"));
        assert!(txt.contains("Line 1"));
        assert!(txt.contains("Line 2"));
        assert!(!txt.contains("alert"));
        assert!(!txt.contains("color:red"));
    }

    #[test]
    fn parses_ddg_html_results_and_unwraps_uddg_redirects() {
        let sample = r##"
        <div class="result">
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.rust-lang.org%2F&amp;rut=abc">Rust Programming Language</a>
          <a class="result__snippet" href="#">A language empowering <b>everyone</b> to build reliable software.</a>
        </div>"##;
        let res = parse_ddg_html_results(sample, 5);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].title, "Rust Programming Language");
        assert_eq!(res[0].url, "https://www.rust-lang.org/");
        assert!(res[0].snippet.contains("empowering everyone"));
    }
}
