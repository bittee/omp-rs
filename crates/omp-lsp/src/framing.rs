use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::error::{LspError, LspResult};

/// Maximum header block size (`8 KiB`) allowed for LSP/DAP `Content-Length` framing.
pub const MAX_HEADER_BYTES: usize = 8 * 1024;

/// Maximum JSON payload size (`16 MiB`) allowed for a single LSP/DAP frame.
pub const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Reads a single raw `Content-Length` framed payload from `reader`.
///
/// Returns `Ok(None)` only on a clean EOF before any header bytes are read.
/// Rejects headers exceeding [`MAX_HEADER_BYTES`] or payloads exceeding [`MAX_MESSAGE_BYTES`].
pub async fn read_raw_frame<R: AsyncRead + Unpin>(reader: &mut R) -> LspResult<Option<Vec<u8>>> {
    let mut header_buf = Vec::with_capacity(64);
    let mut byte = [0u8; 1];

    loop {
        let n = reader.read(&mut byte).await?;
        if n == 0 {
            if header_buf.is_empty() {
                return Ok(None);
            }
            return Err(LspError::Framing(
                "unexpected EOF while reading frame headers".to_string(),
            ));
        }

        if header_buf.len() >= MAX_HEADER_BYTES {
            return Err(LspError::Framing(format!(
                "frame header exceeds MAX_HEADER_BYTES ({MAX_HEADER_BYTES})"
            )));
        }
        header_buf.push(byte[0]);

        if header_buf.ends_with(b"\r\n\r\n") || header_buf.ends_with(b"\n\n") {
            break;
        }
    }

    let content_length = parse_content_length(&header_buf)?;
    if content_length > MAX_MESSAGE_BYTES {
        return Err(LspError::Framing(format!(
            "frame payload length {content_length} exceeds MAX_MESSAGE_BYTES ({MAX_MESSAGE_BYTES})"
        )));
    }

    let mut payload = vec![0u8; content_length];
    reader.read_exact(&mut payload).await.map_err(|err| {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            LspError::Framing(format!(
                "unexpected EOF reading {content_length}-byte frame body"
            ))
        } else {
            LspError::Io(err)
        }
    })?;

    Ok(Some(payload))
}

/// Reads and deserializes a single `Content-Length` framed JSON message from `reader`.
///
/// Returns `Ok(None)` on a clean EOF between frames.
pub async fn read_frame<R: AsyncRead + Unpin>(reader: &mut R) -> LspResult<Option<Value>> {
    let Some(raw) = read_raw_frame(reader).await? else {
        return Ok(None);
    };
    let value: Value = serde_json::from_slice(&raw)?;
    Ok(Some(value))
}

/// Writes a raw payload with a `Content-Length` header and flushes `writer`.
pub async fn write_raw_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &[u8],
) -> LspResult<()> {
    if payload.len() > MAX_MESSAGE_BYTES {
        return Err(LspError::Framing(format!(
            "frame payload length {} exceeds MAX_MESSAGE_BYTES ({MAX_MESSAGE_BYTES})",
            payload.len()
        )));
    }
    let header = format!("Content-Length: {}\r\n\r\n", payload.len());
    writer.write_all(header.as_bytes()).await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Serializes `message` to JSON and writes it as a `Content-Length` framed message.
pub async fn write_frame<W: AsyncWrite + Unpin, T: Serialize + Sync>(
    writer: &mut W,
    message: &T,
) -> LspResult<()> {
    let payload = serde_json::to_vec(message)?;
    write_raw_frame(writer, &payload).await
}

fn parse_content_length(header_bytes: &[u8]) -> LspResult<usize> {
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|err| LspError::Framing(format!("non-UTF-8 frame header: {err}")))?;

    let mut content_length: Option<usize> = None;
    for raw_line in header_str.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(LspError::Framing(format!(
                "malformed header line: '{line}'"
            )));
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            let parsed = value.trim().parse::<usize>().map_err(|err| {
                LspError::Framing(format!("invalid Content-Length '{}': {err}", value.trim()))
            })?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(LspError::Framing(format!(
                        "conflicting Content-Length headers: {prev} vs {parsed}"
                    )));
                }
            } else {
                content_length = Some(parsed);
            }
        }
    }

    content_length.ok_or_else(|| LspError::Framing("missing Content-Length header".to_string()))
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::io::{AsyncWriteExt, duplex};

    use super::*;

    #[tokio::test]
    async fn roundtrip_multiple_frames_over_duplex() {
        let (mut client, mut server) = duplex(64 * 1024);

        let msg1 = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"});
        let msg2 = json!({"jsonrpc": "2.0", "method": "initialized", "params": {}});

        write_frame(&mut client, &msg1).await.expect("write msg1");
        write_frame(&mut client, &msg2).await.expect("write msg2");
        client.shutdown().await.expect("shutdown");

        let read1 = read_frame(&mut server)
            .await
            .expect("read msg1")
            .expect("frame 1");
        let read2 = read_frame(&mut server)
            .await
            .expect("read msg2")
            .expect("frame 2");
        let eof = read_frame(&mut server).await.expect("clean eof");

        assert_eq!(read1, msg1);
        assert_eq!(read2, msg2);
        assert!(eof.is_none());
    }

    #[tokio::test]
    async fn rejects_oversized_header() {
        let (mut client, mut server) = duplex(32 * 1024);
        tokio::spawn(async move {
            let filler = "X-Extra: ".to_string() + &"a".repeat(MAX_HEADER_BYTES + 64) + "\r\n\r\n";
            let _ = client.write_all(filler.as_bytes()).await;
        });

        let err = read_frame(&mut server)
            .await
            .expect_err("oversized header must fail");
        assert!(matches!(err, LspError::Framing(_)));
    }

    #[tokio::test]
    async fn rejects_oversized_content_length_without_reading_body() {
        let (mut client, mut server) = duplex(1024);
        tokio::spawn(async move {
            let hdr = format!("Content-Length: {}\r\n\r\n", MAX_MESSAGE_BYTES + 1);
            let _ = client.write_all(hdr.as_bytes()).await;
        });

        let err = read_frame(&mut server)
            .await
            .expect_err("oversized message must fail");
        assert!(matches!(err, LspError::Framing(_)));
    }

    #[tokio::test]
    async fn rejects_missing_content_length_and_truncated_body() {
        let (mut client, mut server) = duplex(1024);
        tokio::spawn(async move {
            let _ = client
                .write_all(b"Content-Type: application/vscode-jsonrpc\r\n\r\n{}")
                .await;
        });
        let err = read_frame(&mut server)
            .await
            .expect_err("missing Content-Length must fail");
        assert!(matches!(err, LspError::Framing(_)));

        let (mut client2, mut server2) = duplex(1024);
        tokio::spawn(async move {
            let _ = client2
                .write_all(b"Content-Length: 50\r\n\r\n{\"a\":1}")
                .await;
            let _ = client2.shutdown().await;
        });
        let err2 = read_frame(&mut server2)
            .await
            .expect_err("truncated body must fail");
        assert!(matches!(err2, LspError::Framing(_)));
    }

    #[tokio::test]
    async fn accepts_case_insensitive_header_and_content_type() {
        let (mut client, mut server) = duplex(1024);
        let payload =
            br#"{"type":"response","seq":1,"request_seq":1,"success":true,"command":"initialize"}"#;
        tokio::spawn(async move {
            let frame = format!(
                "content-type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n",
                payload.len()
            );
            client.write_all(frame.as_bytes()).await.unwrap();
            client.write_all(payload).await.unwrap();
        });

        let msg = read_frame(&mut server)
            .await
            .expect("read frame")
            .expect("some frame");
        assert_eq!(msg["command"], "initialize");
    }
}
