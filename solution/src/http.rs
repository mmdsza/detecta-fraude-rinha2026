//! Minimal HTTP/1.1 for the two endpoints we serve. Portable (no syscalls) so
//! it can be unit-tested anywhere.
//!
//! There are only six possible fraud responses (score in {0,.2,.4,.6,.8,1}),
//! so the whole response — status line, headers, body — is precomputed and the
//! handler just writes the right byte slice.

pub enum Req {
    /// GET /ready
    Ready,
    /// GET /stats — our own server-side latency histogram (diagnostic).
    Stats,
    /// POST /fraud-score — body is `[start, start+len)` within the input buffer.
    Fraud { body: usize, len: usize },
    /// Anything else.
    Other,
}

/// Try to parse one request from `buf`. Returns `(req, consumed_bytes)` or
/// `None` if more bytes are needed.
pub fn parse(buf: &[u8]) -> Option<(Req, usize)> {
    let head_end = find_crlfcrlf(buf)?;
    let header_len = head_end + 4;

    if buf.len() >= 4 && &buf[0..4] == b"GET " {
        if buf.len() >= 10 && &buf[4..10] == b"/stats" {
            return Some((Req::Stats, header_len));
        }
        return Some((Req::Ready, header_len));
    }
    if buf.len() >= 5 && &buf[0..5] == b"POST " {
        let cl = content_length(&buf[..header_len]).unwrap_or(0);
        let total = header_len + cl;
        if buf.len() < total {
            return None; // body not fully arrived
        }
        return Some((Req::Fraud { body: header_len, len: cl }, total));
    }
    Some((Req::Other, header_len))
}

#[inline]
fn find_crlfcrlf(b: &[u8]) -> Option<usize> {
    if b.len() < 4 {
        return None;
    }
    let mut i = 0;
    while i + 3 < b.len() {
        if b[i] == b'\r' && b[i + 1] == b'\n' && b[i + 2] == b'\r' && b[i + 3] == b'\n' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Case-insensitive Content-Length lookup within the header block.
fn content_length(head: &[u8]) -> Option<usize> {
    let key = b"content-length:";
    let mut i = 0;
    'outer: while i + key.len() < head.len() {
        for k in 0..key.len() {
            let c = head[i + k];
            let lc = c | 0x20; // ASCII lowercase
            if lc != key[k] {
                i += 1;
                continue 'outer;
            }
        }
        // matched the key; parse the number after optional spaces
        let mut j = i + key.len();
        while j < head.len() && (head[j] == b' ' || head[j] == b'\t') {
            j += 1;
        }
        let mut n = 0usize;
        let mut any = false;
        while j < head.len() && head[j].is_ascii_digit() {
            n = n * 10 + (head[j] - b'0') as usize;
            j += 1;
            any = true;
        }
        return if any { Some(n) } else { None };
    }
    None
}

/// Precomputed responses: index 0..=5 = fraud-neighbour count, plus /ready and
/// a 404. Built once and shared as `&'static`.
pub struct Responses {
    pub fraud: [Vec<u8>; 6],
    pub ready: Vec<u8>,
    pub not_found: Vec<u8>,
}

impl Responses {
    pub fn new() -> Self {
        let mk = |body: &str| -> Vec<u8> {
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        };
        let fraud = [
            mk("{\"approved\":true,\"fraud_score\":0.0}"),
            mk("{\"approved\":true,\"fraud_score\":0.2}"),
            mk("{\"approved\":true,\"fraud_score\":0.4}"),
            mk("{\"approved\":false,\"fraud_score\":0.6}"),
            mk("{\"approved\":false,\"fraud_score\":0.8}"),
            mk("{\"approved\":false,\"fraud_score\":1.0}"),
        ];
        Responses {
            fraud,
            ready: b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec(),
            not_found: b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec(),
        }
    }

    #[inline]
    pub fn for_fraud_count(&self, c: u8) -> &[u8] {
        &self.fraud[(c as usize).min(5)]
    }
}

impl Default for Responses {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_post_with_body() {
        let req = b"POST /fraud-score HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello";
        let (r, consumed) = parse(req).unwrap();
        match r {
            Req::Fraud { body, len } => {
                assert_eq!(len, 5);
                assert_eq!(&req[body..body + len], b"hello");
                assert_eq!(consumed, req.len());
            }
            _ => panic!("expected Fraud"),
        }
    }

    #[test]
    fn incomplete_body_needs_more() {
        let req = b"POST /fraud-score HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort";
        assert!(parse(req).is_none());
    }

    #[test]
    fn parses_ready() {
        let req = b"GET /ready HTTP/1.1\r\nHost: x\r\n\r\n";
        let (r, consumed) = parse(req).unwrap();
        assert!(matches!(r, Req::Ready));
        assert_eq!(consumed, req.len());
    }

    #[test]
    fn response_lengths_consistent() {
        let r = Responses::new();
        for c in 0..6u8 {
            let resp = r.for_fraud_count(c);
            assert!(resp.windows(4).any(|w| w == b"\r\n\r\n"));
        }
    }
}
