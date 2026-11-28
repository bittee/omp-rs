use std::time::Duration;

use omp_core::vfs::SecretMasker;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::docs::{parse_http_url, validate_url_ssrf};
use crate::error::{ToolsetError, ToolsetResult};

const DEFAULT_GITHUB_API: &str = "https://api.github.com";
const MAX_GITHUB_BYTES: usize = 512 * 1024;
const GITHUB_TIMEOUT_SECS: u64 = 20;

/// Wrapped untrusted GitHub API payload scrubbed through [`SecretMasker`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GitHubResponse {
    pub status: u16,
    pub endpoint: String,
    pub payload: Value,
    pub untrusted_text: String,
}

/// Native SSRF-guarded GitHub REST API wrapper (`get_issue`, `list_issues`, `get_pr`, `get_pr_diff`, `comment`).
#[derive(Debug, Default, Clone, Copy)]
pub struct GitHubToolset;

impl GitHubToolset {
    pub async fn get_issue(
        owner: &str,
        repo: &str,
        number: u64,
        api_base: Option<&str>,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<GitHubResponse> {
        let path = format!(
            "/repos/{}/{}/issues/{number}",
            validate_slug(owner)?,
            validate_slug(repo)?
        );
        request_github_json(
            reqwest::Method::GET,
            &path,
            None,
            "application/vnd.github+json",
            api_base,
            allow_private,
            masker,
        )
        .await
    }

    pub async fn list_issues(
        owner: &str,
        repo: &str,
        state: &str,
        limit: usize,
        api_base: Option<&str>,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<GitHubResponse> {
        let clean_state = match state {
            "open" | "closed" | "all" => state,
            other => {
                return Err(ToolsetError::InvalidArg(format!(
                    "invalid issue state '{other}'; expected open, closed, or all"
                )));
            }
        };
        let per_page = limit.clamp(1, 50);
        let path = format!(
            "/repos/{}/{}/issues?state={clean_state}&per_page={per_page}",
            validate_slug(owner)?,
            validate_slug(repo)?
        );
        request_github_json(
            reqwest::Method::GET,
            &path,
            None,
            "application/vnd.github+json",
            api_base,
            allow_private,
            masker,
        )
        .await
    }

    pub async fn get_pr(
        owner: &str,
        repo: &str,
        number: u64,
        api_base: Option<&str>,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<GitHubResponse> {
        let path = format!(
            "/repos/{}/{}/pulls/{number}",
            validate_slug(owner)?,
            validate_slug(repo)?
        );
        request_github_json(
            reqwest::Method::GET,
            &path,
            None,
            "application/vnd.github+json",
            api_base,
            allow_private,
            masker,
        )
        .await
    }

    pub async fn get_pr_diff(
        owner: &str,
        repo: &str,
        number: u64,
        api_base: Option<&str>,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<GitHubResponse> {
        let path = format!(
            "/repos/{}/{}/pulls/{number}",
            validate_slug(owner)?,
            validate_slug(repo)?
        );
        request_github_json(
            reqwest::Method::GET,
            &path,
            None,
            "application/vnd.github.v3.diff",
            api_base,
            allow_private,
            masker,
        )
        .await
    }

    pub async fn comment(
        owner: &str,
        repo: &str,
        number: u64,
        body: &str,
        api_base: Option<&str>,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<GitHubResponse> {
        if body.trim().is_empty() {
            return Err(ToolsetError::InvalidArg(
                "GitHub comment body must not be empty".to_string(),
            ));
        }
        let path = format!(
            "/repos/{}/{}/issues/{number}/comments",
            validate_slug(owner)?,
            validate_slug(repo)?
        );
        let payload = json!({ "body": body });
        request_github_json(
            reqwest::Method::POST,
            &path,
            Some(payload),
            "application/vnd.github+json",
            api_base,
            allow_private,
            masker,
        )
        .await
    }
}

async fn request_github_json(
    method: reqwest::Method,
    path_and_query: &str,
    json_body: Option<Value>,
    accept_header: &str,
    api_base_override: Option<&str>,
    allow_private: bool,
    masker: &SecretMasker,
) -> ToolsetResult<GitHubResponse> {
    let env_base = std::env::var("OMP_GITHUB_API_URL").ok();
    let base = api_base_override
        .or(env_base.as_deref())
        .unwrap_or(DEFAULT_GITHUB_API)
        .trim_end_matches('/');
    let full = format!("{base}{path_and_query}");
    let url: Url = parse_http_url(&full)?;
    validate_url_ssrf(&url, allow_private).await?;

    let client = reqwest::Client::builder()
        .use_rustls_tls()
        .gzip(true)
        .brotli(true)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(GITHUB_TIMEOUT_SECS))
        .user_agent("omp-rs-github/0.1")
        .build()?;

    let mut req = client
        .request(method, url.clone())
        .header(reqwest::header::ACCEPT, accept_header);

    if let Ok(token) = std::env::var("GITHUB_TOKEN").or_else(|_| std::env::var("GH_TOKEN")) {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            req = req.bearer_auth(trimmed);
        }
    }
    if let Some(body) = json_body {
        req = req.json(&body);
    }

    let mut resp = req.send().await?;
    let status = resp.status().as_u16();
    let mut bytes = Vec::with_capacity(8192);
    while let Some(chunk) = resp.chunk().await? {
        let remaining = MAX_GITHUB_BYTES.saturating_sub(bytes.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        bytes.extend_from_slice(&chunk[..take]);
    }

    let raw_text = String::from_utf8_lossy(&bytes).into_owned();
    let masked_raw = masker.mask_text(&raw_text);
    let parsed_val =
        serde_json::from_str::<Value>(&masked_raw).unwrap_or_else(|_| json!({ "raw": masked_raw }));
    let untrusted_text = format!(
        "<untrusted_external_data source=\"github\">\n{masked_raw}\n</untrusted_external_data>"
    );

    Ok(GitHubResponse {
        status,
        endpoint: url.path().to_string(),
        payload: parsed_val,
        untrusted_text,
    })
}

fn validate_slug(raw: &str) -> ToolsetResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || matches!(trimmed, "." | "..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(ToolsetError::InvalidArg(format!(
            "invalid GitHub owner/repo identifier '{raw}'"
        )));
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn github_rejects_bad_slugs_blocks_ssrf_and_masks_secrets() {
        let masker = SecretMasker::new();
        assert!(
            GitHubToolset::get_issue("../etc", "repo", 1, None, false, &masker)
                .await
                .is_err()
        );
        let ssrf = GitHubToolset::get_issue(
            "owner",
            "repo",
            1,
            Some("http://127.0.0.1:9"),
            false,
            &masker,
        )
        .await
        .expect_err("ssrf");
        assert!(matches!(ssrf, ToolsetError::SsrfBlocked(_)));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 2048];
            let _ = sock.read(&mut buf).await;
            let body = r#"{"number":42,"title":"Leak ghp_1234567890abcdef1234567890abcdef1234"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let api_base = format!("http://{addr}");
        let res = GitHubToolset::get_issue("octo", "omp", 42, Some(&api_base), true, &masker)
            .await
            .expect("issue");
        srv.await.unwrap();

        assert_eq!(res.status, 200);
        assert!(
            res.untrusted_text
                .contains("<untrusted_external_data source=\"github\">")
        );
        assert!(!res.untrusted_text.contains("ghp_1234567890abcdef"));
    }
}
