//! Fetch verified mirror objects or the pinned byte range inside a Hub package.
//! The caller publishes the temporary file only after checking its digest.
use crate::V;
use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::path::Path;
use std::time::{Duration, Instant};
use tempfile::NamedTempFile;
use ureq::http::{Response, Uri};
use ureq::tls::{RootCerts, TlsConfig};

const RESERVE: u64 = 64 << 20;
const TIMEOUT: Duration = Duration::from_secs(120);

fn mirror_url(base: &str, sha: &str) -> Result<String> {
    let uri: Uri = base.parse().context("Invalid mirror URL")?;
    ensure!(
        matches!(uri.scheme_str(), Some("https" | "http"))
            && uri.host().is_some_and(|host| !host.is_empty())
            && !base.contains('#'),
        "Expected an HTTP(S) mirror with a host and no fragment"
    );
    // Keep signed queries byte-for-byte, including any escaped characters.
    let split = base.find('?').unwrap_or(base.len());
    Ok(format!(
        "{}/{sha}{}",
        base[..split].trim_end_matches('/'),
        &base[split..]
    ))
}

fn copy(
    mut reader: impl Read,
    out: &mut NamedTempFile,
    length: Option<u64>,
    deadline: Instant,
) -> Result<u64> {
    let mut buffer = vec![0; 1 << 20];
    let mut done = 0;
    let mut check_at = 0;
    while Some(done) != length {
        ensure!(
            Instant::now() < deadline,
            "Exceeded one-hour transfer limit"
        );
        let remaining = length.map(|size| size - done);
        if done >= check_at {
            let parent = out.path().parent().context("Missing cache directory")?;
            ensure!(
                fs2::available_space(parent)? >= RESERVE.saturating_add(remaining.unwrap_or(0)),
                "Insufficient free space in model cache"
            );
            check_at = done + (8 << 20);
        }
        let max = remaining.unwrap_or(u64::MAX).min(buffer.len() as u64) as usize;
        let n = reader.read(&mut buffer[..max])?;
        if n == 0 {
            if length.is_some() {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
            }
            break;
        }
        out.write_all(&buffer[..n]).context("Writing model cache")?;
        done += n as u64;
    }
    Ok(done)
}

struct Object {
    url: String,
    start: u64,
    length: Option<u64>,
    hub: bool,
}

impl Object {
    fn range(&self, position: u64) -> Option<String> {
        if !self.hub && position == 0 {
            return None;
        }
        let end = self
            .length
            .map(|n| (self.start + n - 1).to_string())
            .unwrap_or_default();
        Some(format!("bytes={}-{end}", self.start + position))
    }

    fn receive(
        &self,
        mut response: Response<ureq::Body>,
        out: &mut NamedTempFile,
        deadline: Instant,
    ) -> Result<u64> {
        let headers = response.headers();
        let declared = headers
            .get("Content-Length")
            .map(|s| -> Result<u64> { Ok(s.to_str()?.parse()?) })
            .transpose()?;
        let partial = response.status().as_u16() == 206;
        if partial {
            let offset = self.start + out.stream_position()?;
            let range = headers
                .get("Content-Range")
                .context("Missing download range")?
                .to_str()?;
            ensure!(
                range.starts_with(&format!("bytes {offset}-")),
                "Unexpected download range"
            );
        } else {
            // Some origins ignore Range. Drop any earlier prefix before restarting.
            out.rewind()?;
            out.as_file().set_len(0)?;
        }
        let mut reader = response.body_mut().as_reader();
        let mut skipped = 0;
        if !partial && self.start != 0 {
            skipped = io::copy(&mut reader.by_ref().take(self.start), &mut io::sink())?;
            if skipped != self.start {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
            }
        }
        let position = out.stream_position()?;
        let remaining = self.length.map(|len| len - position);
        if !self.hub
            && let (Some(size), Some(want)) = (declared, remaining)
        {
            ensure!(size <= want, "Oversized mirror object");
        }
        let written = copy(&mut reader, out, remaining.or(declared), deadline)?;
        if !self.hub && remaining.is_some() && declared.is_none() {
            ensure!(reader.read(&mut [0])? == 0, "Oversized mirror object");
        }
        Ok(skipped + written)
    }
}

fn delay(attempt: u32, hint: Option<&str>) -> Option<Duration> {
    let seconds = hint
        .and_then(|s| {
            s.parse::<u64>().ok().or_else(|| {
                let time = chrono::DateTime::parse_from_rfc2822(s).ok()?;
                Some((time.timestamp() - chrono::Utc::now().timestamp()).max(0) as u64)
            })
        })
        .unwrap_or(0)
        .max(1 << attempt);
    if seconds > 120 {
        return None;
    }
    let jitter = u64::from(getrandom::u32().unwrap_or_default()) % (seconds.min(10) * 1000);
    Some(Duration::from_millis(seconds * 1000 + jitter))
}

fn transfer(obj: &Object, out: &mut NamedTempFile, deadline: Instant) -> Result<u64> {
    let mut roots = RootCerts::PlatformVerifier;
    let mut transferred = 0;
    for attempt in 0..3 {
        let budget = deadline
            .checked_duration_since(Instant::now())
            .context("Exceeded one-hour transfer limit")?;
        let config = ureq::Agent::config_builder()
            .tls_config(TlsConfig::builder().root_certs(roots.clone()).build())
            .https_only(
                obj.url
                    .get(..8)
                    .is_some_and(|s| s.eq_ignore_ascii_case("https://")),
            )
            .timeout_global(Some(budget))
            .timeout_connect(Some(TIMEOUT))
            .timeout_per_read(Some(TIMEOUT))
            .http_status_as_error(false);
        #[cfg(test)]
        let config = config.proxy(None);
        let agent = config.build().new_agent();
        let mut request = agent
            .get(obj.url.as_str())
            .header("Accept-Encoding", "identity");
        let before = out.stream_position()?;
        if let Some(range) = obj.range(before) {
            request = request.header("Range", range);
        }
        let mut pause = delay(attempt, None);
        let reason = match request.call() {
            Ok(response) if matches!(response.status().as_u16(), 200 | 206) => {
                match obj.receive(response, out, deadline) {
                    Ok(n) => return Ok(transferred + n),
                    Err(err) if err.is::<io::Error>() => {
                        let position = out.stream_position()?;
                        transferred += position.saturating_sub(before);
                        if Some(position) == obj.length {
                            return Err(err);
                        }
                        format!("Interrupted transfer: {err}")
                    }
                    Err(err) => return Err(err),
                }
            }
            Ok(response) => {
                let status = response.status().as_u16();
                ensure!(matches!(status, 408 | 429 | 500..=599), "HTTP {status}");
                pause = delay(
                    attempt,
                    response
                        .headers()
                        .get("Retry-After")
                        .and_then(|v| v.to_str().ok()),
                );
                format!("HTTP {status}")
            }
            Err(ureq::Error::Rustls(_) | ureq::Error::Tls(_)) => {
                // Public roots remain available on hosts without a configured trust store.
                roots = RootCerts::WebPki;
                "TLS connection failed".to_owned()
            }
            // Avoid writing a signed URL from the transport error into a persistent report.
            Err(_) => "Connection failed".to_owned(),
        };
        match pause {
            Some(wait) if attempt < 2 && Instant::now() + wait < deadline => {
                std::thread::sleep(wait)
            }
            _ => bail!("{reason}"),
        }
    }
    unreachable!()
}

pub fn fetch(
    base: Option<&str>,
    source: Option<&V>,
    sha: &str,
    out: &mut NamedTempFile,
) -> Result<u64> {
    let deadline = Instant::now() + Duration::from_secs(3600);
    let length = source.and_then(|spec| spec["length"].as_u64());
    let object = match base.filter(|s| !s.is_empty()) {
        Some(base) if !base.contains("://") => {
            let src = File::open(Path::new(base).join(sha))?;
            let size = src.metadata()?.len();
            ensure!(
                length.is_none_or(|n| n == size),
                "Invalid mirror length for {sha}"
            );
            return copy(src, out, Some(size), deadline);
        }
        Some(base) => Object {
            url: mirror_url(base, sha)?,
            start: 0,
            length,
            hub: false,
        },
        None => {
            let spec = source.context("No Hub source or mirror")?;
            let start = spec["offset"].as_u64().context("Missing Hub offset")?;
            let size = length.context("Missing Hub length")?;
            ensure!(
                size != 0 && start.checked_add(size).is_some(),
                "Invalid Hub range"
            );
            let url = spec["source"]
                .as_str()
                .context("Missing Hub source")?
                .to_owned();
            ensure!(url.starts_with("https://"), "Hub source requires HTTPS");
            Object {
                url,
                start,
                length,
                hub: true,
            }
        }
    };
    transfer(&object, out, deadline).with_context(|| format!("Download failed for {sha}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    fn hub() -> Object {
        Object {
            url: String::new(),
            start: 3,
            length: Some(5),
            hub: true,
        }
    }

    #[test]
    fn signed_mirror_path() {
        assert_eq!(
            mirror_url("https://mirror.example/models/?sig=a%2Bb", "hash").unwrap(),
            "https://mirror.example/models/hash?sig=a%2Bb"
        );
        for invalid in ["ftp://host/", "https:///missing-host", "http://host/#frag"] {
            assert!(mirror_url(invalid, "hash").is_err());
        }
        assert!(
            Object {
                hub: false,
                start: 0,
                ..hub()
            }
            .range(0)
            .is_none()
        );
    }

    #[test]
    fn server_ignores_range_or_returns_wrong_offset() -> Result<()> {
        let mut out = NamedTempFile::new()?;
        out.write_all(b"old")?;
        let deadline = Instant::now() + TIMEOUT;
        let ignored = Response::new(ureq::Body::builder().data(b"hdrgraphtrailer".to_vec()));
        assert_eq!(hub().receive(ignored, &mut out, deadline)?, 8);
        assert_eq!(std::fs::read(out.path())?, b"graph");
        out.rewind()?;
        let wrong = Response::builder()
            .status(206)
            .header("Content-Range", "bytes 4-8/12")
            .body(ureq::Body::builder().data(b"graph".to_vec()))?;
        assert!(hub().receive(wrong, &mut out, deadline).is_err());
        Ok(())
    }

    #[test]
    fn resume_at_absolute_offset() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}/package", listener.local_addr()?);
        let server = std::thread::spawn(move || {
            for (offset, end, body) in [(3, 4, "gr"), (5, 7, "aph")] {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_read_timeout(Some(TIMEOUT)).unwrap();
                let request = BufReader::new(&stream)
                    .lines()
                    .map_while(io::Result::ok)
                    .take_while(|line| !line.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
                    .to_lowercase();
                assert!(request.contains(&format!("range: bytes={offset}-7")));
                write!(
                    stream,
                    "HTTP/1.1 206 Partial Content\r\nConnection: close\r\n\
                    Content-Range: bytes {offset}-{end}/12\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        let mut out = NamedTempFile::new()?;
        assert_eq!(
            transfer(&Object { url, ..hub() }, &mut out, Instant::now() + TIMEOUT)?,
            5
        );
        server.join().unwrap();
        assert_eq!(std::fs::read(out.path())?, b"graph");
        Ok(())
    }

    #[test]
    fn mirror_size_and_deadline() -> Result<()> {
        let deadline = Instant::now() + TIMEOUT;
        let mut out = NamedTempFile::new()?;
        let mirror = Object {
            start: 0,
            hub: false,
            ..hub()
        };
        let trailer = Response::new(ureq::Body::builder().data(b"graphtrailer".to_vec()));
        assert!(mirror.receive(trailer, &mut out, deadline).is_err());
        assert!(copy(&b"graph"[..], &mut out, None, Instant::now()).is_err());
        Ok(())
    }

    #[test]
    fn respect_retry_after() {
        let pause = delay(1, Some("30")).unwrap().as_secs();
        assert!((30..40).contains(&pause));
        let hint = (chrono::Utc::now() + chrono::Duration::seconds(60)).to_rfc2822();
        assert!((59..70).contains(&delay(1, Some(&hint)).unwrap().as_secs()));
        assert_eq!(delay(0, Some("900")), None);
    }
}
