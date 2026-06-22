//! Single-threaded epoll worker. One thread drives every connection:
//!   - its Unix listener accepts the LB's control connection(s);
//!   - each control connection delivers client fds via SCM_RIGHTS;
//!   - each client fd is a TCP connection (passed from the LB) we serve HTTP on,
//!     keep-alive, until it closes.
//! Linux only.
//!
//! The worker also records the *server-side* handling time of every request
//! (parse + search + write, excluding network/epoll wakeup) into a microsecond
//! histogram, exposed at `GET /stats`. That isolates how fast the code actually
//! is from whatever the transport/scheduler adds on top.

use crate::http::{self, Req, Responses};
use crate::index::IndexReader;
use crate::net::*;
use crate::parse::parse_payload;
use crate::vectorize::vectorize_q;
use std::path::Path;
use std::time::Instant;

const KIND_NONE: u8 = 0;
const KIND_LISTENER: u8 = 1;
const KIND_LBCONN: u8 = 2;
const KIND_CLIENT: u8 = 3;

const HBUCKETS: usize = 8192; // 1µs buckets [0, 8190], 8191 = overflow

struct Slot {
    kind: u8,
    buf: Vec<u8>,
}
impl Slot {
    fn empty() -> Self {
        Slot { kind: KIND_NONE, buf: Vec::new() }
    }
}

struct Slots {
    v: Vec<Slot>,
}
impl Slots {
    fn new() -> Self {
        Slots { v: Vec::new() }
    }
    fn ensure(&mut self, fd: Fd) {
        let idx = fd as usize;
        if idx >= self.v.len() {
            self.v.resize_with(idx + 1, Slot::empty);
        }
    }
    fn set_kind(&mut self, fd: Fd, kind: u8) {
        self.ensure(fd);
        self.v[fd as usize].kind = kind;
    }
    fn kind(&self, fd: Fd) -> u8 {
        self.v.get(fd as usize).map(|s| s.kind).unwrap_or(KIND_NONE)
    }
    fn clear(&mut self, fd: Fd) {
        if let Some(s) = self.v.get_mut(fd as usize) {
            s.kind = KIND_NONE;
            s.buf.clear();
        }
    }
}

struct Ctx<'a> {
    ep: &'a Epoll,
    slots: Slots,
    rbuf: Vec<u8>,
    hist: Vec<u64>,
    index: &'a IndexReader,
    responses: &'a Responses,
    listener: Fd,
}

pub fn run_worker(sock_path: &Path, index: &IndexReader, responses: &Responses) -> std::io::Result<()> {
    let listener = unix_listener(sock_path)?;
    let ep = Epoll::new()?;
    ep.add(listener, EPOLLIN)?;

    let spin_us: u64 = std::env::var("EPOLL_SPIN_US")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut ctx = Ctx {
        ep: &ep,
        slots: Slots::new(),
        rbuf: vec![0u8; 64 * 1024],
        hist: vec![0u64; HBUCKETS],
        index,
        responses,
        listener,
    };
    ctx.slots.set_kind(listener, KIND_LISTENER);

    if let Some(parent) = sock_path.parent() {
        if let Some(stem) = sock_path.file_stem() {
            let _ = std::fs::write(parent.join(format!("{}.ready", stem.to_string_lossy())), b"1");
        }
    }

    let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; 1024];
    loop {
        let n = ep.wait(&mut events, -1)?;
        for ev in &events[..n] {
            dispatch(ev.u64 as Fd, &mut ctx);
        }
        // Optional bounded busy-poll: after a wakeup, keep the thread hot for a
        // few µs to catch back-to-back requests without paying another sleep.
        if spin_us > 0 {
            let start = Instant::now();
            while (start.elapsed().as_micros() as u64) < spin_us {
                let m = ep.wait(&mut events, 0)?;
                if m == 0 {
                    continue;
                }
                for ev in &events[..m] {
                    dispatch(ev.u64 as Fd, &mut ctx);
                }
            }
        }
    }
}

fn dispatch(fd: Fd, ctx: &mut Ctx) {
    match ctx.slots.kind(fd) {
        KIND_LISTENER => {
            while let Ok(Some(c)) = accept(ctx.listener) {
                let _ = set_nonblocking(c);
                ctx.slots.set_kind(c, KIND_LBCONN);
                let _ = ctx.ep.add(c, EPOLLIN);
            }
        }
        KIND_LBCONN => {
            let mut fds = Vec::new();
            let mut closed = false;
            loop {
                let before = fds.len();
                if recv_fds(fd, &mut fds, &mut closed).is_err() {
                    closed = true;
                    break;
                }
                if closed || fds.len() == before {
                    break;
                }
            }
            for cfd in fds {
                let _ = set_nonblocking(cfd);
                set_tcp_nodelay(cfd);
                ctx.slots.set_kind(cfd, KIND_CLIENT);
                if ctx.ep.add(cfd, EPOLLIN).is_err() {
                    close(cfd);
                    ctx.slots.clear(cfd);
                }
            }
            if closed {
                ctx.ep.del(fd);
                close(fd);
                ctx.slots.clear(fd);
            }
        }
        KIND_CLIENT => {
            if !serve_client(fd, ctx) {
                ctx.ep.del(fd);
                close(fd);
                ctx.slots.clear(fd);
            }
        }
        _ => {}
    }
}

/// Returns false if the connection should be closed.
fn serve_client(fd: Fd, ctx: &mut Ctx) -> bool {
    let n = match read(fd, &mut ctx.rbuf) {
        Ok(Some(0)) => return false, // peer closed
        Ok(Some(n)) => n,
        Ok(None) => return true, // EAGAIN
        Err(_) => return false,
    };

    let buf_was_empty = ctx.slots.v[fd as usize].buf.is_empty();
    if !buf_was_empty {
        ctx.slots.v[fd as usize].buf.extend_from_slice(&ctx.rbuf[..n]);
    }

    let mut consumed = 0usize;
    let mut close_after = false;
    loop {
        // `work` is either the fresh read (common, zero-copy) or the carried-over
        // partial buffer.
        let work: &[u8] = if buf_was_empty {
            &ctx.rbuf[..n]
        } else {
            &ctx.slots.v[fd as usize].buf
        };
        let slice = &work[consumed..];
        let (req, c) = match http::parse(slice) {
            None => break,
            Some(x) => x,
        };

        let t0 = Instant::now();
        let mut record = true;
        let ok = match req {
            Req::Ready => write_all(fd, &ctx.responses.ready).is_ok(),
            Req::Other => write_all(fd, &ctx.responses.not_found).is_ok(),
            Req::Stats => {
                record = false;
                let body = format_stats(&ctx.hist);
                write_all(fd, &body).is_ok()
            }
            Req::Fraud { body, len } => {
                let count = match parse_payload(&slice[body..body + len]) {
                    Some(p) => ctx.index.fraud_count(&vectorize_q(&p)),
                    None => 0,
                };
                write_all(fd, ctx.responses.for_fraud_count(count)).is_ok()
            }
        };
        if record {
            let us = t0.elapsed().as_micros() as usize;
            ctx.hist[us.min(HBUCKETS - 1)] += 1;
        }
        if !ok {
            close_after = true;
            break;
        }
        consumed += c;
    }

    // Reconcile the per-connection buffer with what we consumed.
    if buf_was_empty {
        if consumed < n {
            let rest = ctx.rbuf[consumed..n].to_vec();
            ctx.slots.v[fd as usize].buf.extend_from_slice(&rest);
        }
    } else {
        ctx.slots.v[fd as usize].buf.drain(0..consumed);
    }

    !close_after
}

fn format_stats(hist: &[u64]) -> Vec<u8> {
    let total: u64 = hist.iter().sum();
    let pct = |p: f64| -> usize {
        if total == 0 {
            return 0;
        }
        let target = (total as f64 * p).ceil() as u64;
        let mut cum = 0u64;
        for (us, &c) in hist.iter().enumerate() {
            cum += c;
            if cum >= target {
                return us;
            }
        }
        hist.len() - 1
    };
    let max = hist.iter().rposition(|&c| c > 0).unwrap_or(0);
    let body = format!(
        "server-side request handling (parse+search+write), microseconds\ncount={}\np50={} p90={} p99={} p99.9={} max={}\n",
        total,
        pct(0.50),
        pct(0.90),
        pct(0.99),
        pct(0.999),
        max
    );
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
    .into_bytes()
}
