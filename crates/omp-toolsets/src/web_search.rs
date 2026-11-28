use std::fmt::Write as _;
use std::time::Duration;

use omp_core::vfs::SecretMasker;
use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::docs::{DocsToolset, html_to_markdown, parse_http_url, validate_url_ssrf};
use crate::error::{ToolsetError, ToolsetResult};

const DEFAULT_SEARCH_ENDPOINT: &str = "https://html.duckduckgo.com/html/";
const MAX_SEARCH_BODY_BYTES: usize = 512 * 1024;
const HTTP_TIMEOUT_SECS: u64 = 20;

/// Wrapped untrusted web search output scrubbed through [`SecretMasker`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WebSearchResponse {
    pub query: String,
    pub endpoint: String,
    pub status: u16,
    pub result_count: usize,
    pub untrusted_markdown: String,
}

/// Wrapped untrusted web fetch output scrubbed through [`SecretMasker`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WebFetchResponse {
    pub url: String,
    pub final_url: String,
    pub status: u16,
    pub truncated: bool,
    pub untrusted_markdown: String,
}

/// SSRF-guarded native web search & fetch toolset (`web_search`, `web_fetch`).
#[derive(Debug, Default, Clone, Copy)]
pub struct WebSearchToolset;

impl WebSearchToolset {
    /// Executes an SSRF-guarded search query, converts HTML to Markdown, masks secrets,
    /// and frames output inside `<untrusted_external_data>`.
    pub async fn search(
        query: &str,
        max_results: usize,
        endpoint_override: Option<&str>,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<WebSearchResponse> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Err(ToolsetError::InvalidArg(
                "web_search query must not be empty".to_string(),
            ));
        }

        let env_endpoint = std::env::var("OMP_WEB_SEARCH_URL").ok();
        let base_str = endpoint_override
            .or(env_endpoint.as_deref())
            .unwrap_or(DEFAULT_SEARCH_ENDPOINT);
        let mut target = parse_http_url(base_str)?;
        target.query_pairs_mut().append_pair("q", trimmed);

        validate_url_ssrf(&target, allow_private).await?;

        let client = reqwest::Client::builder()
            .use_rustls_tls()
            .gzip(true)
            .brotli(true)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
            .user_agent("omp-rs-web/0.1")
            .build()?;

        let mut resp = client.get(target.clone()).send().await?;
        let status = resp.status().as_u16();
        let mut buf = Vec::with_capacity(16 * 1024);
        while let Some(chunk) = resp.chunk().await? {
            let remaining = MAX_SEARCH_BODY_BYTES.saturating_sub(buf.len());
            if remaining == 0 {
                break;
            }
            let take = chunk.len().min(remaining);
            buf.extend_from_slice(&chunk[..take]);
        }

        let raw = String::from_utf8_lossy(&buf).into_owned();
        let md = html_to_markdown(&raw);
        let limit = max_results.clamp(1, 20);
        let lines: Vec<String> = md
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(limit * 4)
            .map(|l| masker.mask_text(l))
            .collect();
        let masked_body = lines.join("\n");
        let mut framed = String::new();
        let _ = writeln!(
            framed,
            "<untrusted_external_data source=\"web_search\">\n{masked_body}\n</untrusted_external_data>"
        );

        Ok(WebSearchResponse {
            query: trimmed.to_string(),
            endpoint: redact_url_host(&target),
            status,
            result_count: lines.len(),
            untrusted_markdown: framed,
        })
    }

    /// Fetches a URL with SSRF protection + HTML-to-Markdown conversion + `SecretMasker`
    /// and frames it inside `<untrusted_external_data>`.
    pub async fn fetch(
        url: &str,
        max_bytes: usize,
        allow_private: bool,
        masker: &SecretMasker,
    ) -> ToolsetResult<WebFetchResponse> {
        let fetched = DocsToolset::fetch_markdown(url, max_bytes, allow_private).await?;
        let scrubbed = masker.mask_text(&fetched.markdown);
        let untrusted_markdown = format!(
            "<untrusted_external_data source=\"web_fetch\">\n{scrubbed}\n</untrusted_external_data>"
        );
        Ok(WebFetchResponse {
            url: fetched.url,
            final_url: fetched.final_url,
            status: fetched.status,
            truncated: fetched.truncated,
            untrusted_markdown,
        })
    }
}

fn redact_url_host(url: &Url) -> String {
    format!(
        "{}://{}{}",
        url.scheme(),
        url.host_str().unwrap_or(""),
        url.path()
    )
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn web_search_blocks_ssrf_and_masks_secrets_in_untrusted_framing() {
        let masker = SecretMasker::new();
        let err =
            WebSearchToolset::search("rust", 5, Some("http://127.0.0.1:9/search"), false, &masker)
                .await
                .expect_err("must block loopback");
        assert!(matches!(err, ToolsetError::SsrfBlocked(_)));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 2048];
            let _ = sock.read(&mut buf).await;
            let body = "<html><body><h1>Result</h1><p>token ghp_1234567890abcdef1234567890abcdef1234</p></body></html>";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let endpoint = format!("http://{addr}/search");
        let res = WebSearchToolset::search("rust", 5, Some(&endpoint), true, &masker)
            .await
            .expect("search");
        srv.await.unwrap();

        assert_eq!(res.status, 200);
        assert!(
            res.untrusted_markdown
                .contains("<untrusted_external_data source=\"web_search\">")
        );
        assert!(!res.untrusted_markdown.contains("ghp_1234567890abcdef"));
    }
}
