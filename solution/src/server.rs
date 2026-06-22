//! Single-threaded epoll worker. One thread drives every connection:
//!   - its Unix listener accepts the LB's control connection(s);
//!   - each control connection delivers client fds via SCM_RIGHTS;
//!   - each client fd is a TCP connection (passed from the LB) we serve HTTP on,
//!     keep-alive, until it closes.
//! Linux only.

use crate::http::{self, Req, Responses};
use crate::index::IndexReader;
use crate::net::*;
use crate::parse::parse_payload;
use crate::vectorize::vectorize_q;
use std::path::Path;

const KIND_NONE: u8 = 0;
const KIND_LISTENER: u8 = 1;
const KIND_LBCONN: u8 = 2;
const KIND_CLIENT: u8 = 3;

struct Slot {
    kind: u8,
    buf: Vec<u8>,
}

impl Slot {
    fn empty() -> Self {
        Slot {
            kind: KIND_NONE,
            buf: Vec::new(),
        }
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

pub fn run_worker(sock_path: &Path, index: &IndexReader, responses: &Responses) -> std::io::Result<()> {
    let listener = unix_listener(sock_path)?;
    let ep = Epoll::new()?;
    ep.add(listener, EPOLLIN)?;

    let mut slots = Slots::new();
    slots.set_kind(listener, KIND_LISTENER);

    // Signal readiness for orchestration (the ready-file the compose waits on).
    if let Some(parent) = sock_path.parent() {
        if let Some(stem) = sock_path.file_stem() {
            let _ = std::fs::write(parent.join(format!("{}.ready", stem.to_string_lossy())), b"1");
        }
    }

    let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; 1024];
    let mut rbuf = vec![0u8; 64 * 1024];

    loop {
        let n = ep.wait(&mut events, -1)?;
        for ev in &events[..n] {
            let fd = ev.u64 as Fd;
            match slots.kind(fd) {
                KIND_LISTENER => {
                    while let Ok(Some(c)) = accept(listener) {
                        let _ = set_nonblocking(c);
                        slots.set_kind(c, KIND_LBCONN);
                        let _ = ep.add(c, EPOLLIN);
                    }
                }
                KIND_LBCONN => {
                    let mut fds = Vec::new();
                    let mut closed = false;
                    // Drain all pending passed fds.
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
                        slots.set_kind(cfd, KIND_CLIENT);
                        if ep.add(cfd, EPOLLIN).is_err() {
                            close(cfd);
                            slots.clear(cfd);
                        }
                    }
                    if closed {
                        ep.del(fd);
                        close(fd);
                        slots.clear(fd);
                    }
                }
                KIND_CLIENT => {
                    if !serve_client(fd, &ep, &mut slots, &mut rbuf, index, responses) {
                        ep.del(fd);
                        close(fd);
                        slots.clear(fd);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Returns false if the connection should be closed.
fn serve_client(
    fd: Fd,
    _ep: &Epoll,
    slots: &mut Slots,
    rbuf: &mut [u8],
    index: &IndexReader,
    responses: &Responses,
) -> bool {
    // Drain the socket.
    loop {
        match read(fd, rbuf) {
            Ok(Some(0)) => return false, // peer closed
            Ok(Some(n)) => {
                slots.ensure(fd);
                slots.v[fd as usize].buf.extend_from_slice(&rbuf[..n]);
                if n < rbuf.len() {
                    break; // socket drained
                }
            }
            Ok(None) => break, // EAGAIN
            Err(_) => return false,
        }
    }

    // Process every complete request currently buffered.
    loop {
        let (resp_kind, consumed) = {
            let buf = &slots.v[fd as usize].buf;
            match http::parse(buf) {
                None => break,
                Some((Req::Ready, c)) => (0u8, c),
                Some((Req::Other, c)) => (1u8, c),
                Some((Req::Fraud { body, len }, c)) => {
                    let count = match parse_payload(&buf[body..body + len]) {
                        Some(p) => index.fraud_count(&vectorize_q(&p)),
                        None => 0,
                    };
                    (2u8 + count, c)
                }
            }
        };

        let resp: &[u8] = match resp_kind {
            0 => &responses.ready,
            1 => &responses.not_found,
            other => responses.for_fraud_count(other - 2),
        };
        if write_all(fd, resp).is_err() {
            return false;
        }
        slots.v[fd as usize].buf.drain(0..consumed);
    }
    true
}
