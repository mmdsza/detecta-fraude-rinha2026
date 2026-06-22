//! Thin libc wrappers: Unix sockets, epoll, and SCM_RIGHTS fd passing.
//! Linux only.

use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

pub type Fd = libc::c_int;

#[inline]
fn last_err() -> io::Error {
    io::Error::last_os_error()
}

pub fn close(fd: Fd) {
    unsafe {
        libc::close(fd);
    }
}

pub fn set_nonblocking(fd: Fd) -> io::Result<()> {
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags < 0 || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
            return Err(last_err());
        }
    }
    Ok(())
}

pub fn set_tcp_nodelay(fd: Fd) {
    let one: libc::c_int = 1;
    unsafe {
        libc::setsockopt(
            fd,
            libc::IPPROTO_TCP,
            libc::TCP_NODELAY,
            &one as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

fn sun_addr(path: &Path) -> (libc::sockaddr_un, libc::socklen_t) {
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    let n = bytes.len().min(addr.sun_path.len() - 1);
    for i in 0..n {
        addr.sun_path[i] = bytes[i] as libc::c_char;
    }
    let len = (std::mem::size_of::<libc::sa_family_t>() + n + 1) as libc::socklen_t;
    (addr, len)
}

/// Create a listening AF_UNIX/SOCK_STREAM socket at `path` (unlinking any stale
/// socket first). Non-blocking, large backlog.
pub fn unix_listener(path: &Path) -> io::Result<Fd> {
    unsafe {
        let _ = std::fs::remove_file(path);
        let fd = libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0);
        if fd < 0 {
            return Err(last_err());
        }
        let (addr, len) = sun_addr(path);
        if libc::bind(fd, &addr as *const _ as *const libc::sockaddr, len) < 0 {
            let e = last_err();
            libc::close(fd);
            return Err(e);
        }
        if libc::listen(fd, 1024) < 0 {
            let e = last_err();
            libc::close(fd);
            return Err(e);
        }
        set_nonblocking(fd)?;
        Ok(fd)
    }
}

/// Connect to an AF_UNIX/SOCK_STREAM socket (blocking connect).
pub fn unix_connect(path: &Path) -> io::Result<Fd> {
    unsafe {
        let fd = libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0);
        if fd < 0 {
            return Err(last_err());
        }
        let (addr, len) = sun_addr(path);
        if libc::connect(fd, &addr as *const _ as *const libc::sockaddr, len) < 0 {
            let e = last_err();
            libc::close(fd);
            return Err(e);
        }
        Ok(fd)
    }
}

/// Create a listening TCP socket on `0.0.0.0:port`. Non-blocking, SO_REUSEADDR.
pub fn tcp_listener(port: u16, backlog: libc::c_int) -> io::Result<Fd> {
    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0);
        if fd < 0 {
            return Err(last_err());
        }
        let one: libc::c_int = 1;
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            &one as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        let mut addr: libc::sockaddr_in = std::mem::zeroed();
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_addr.s_addr = libc::INADDR_ANY.to_be();
        addr.sin_port = port.to_be();
        if libc::bind(
            fd,
            &addr as *const _ as *const libc::sockaddr,
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        ) < 0
        {
            let e = last_err();
            libc::close(fd);
            return Err(e);
        }
        if libc::listen(fd, backlog) < 0 {
            let e = last_err();
            libc::close(fd);
            return Err(e);
        }
        set_nonblocking(fd)?;
        Ok(fd)
    }
}

/// accept(); returns Ok(Some(fd)) / Ok(None) on EAGAIN / Err otherwise.
pub fn accept(listener: Fd) -> io::Result<Option<Fd>> {
    let fd = unsafe { libc::accept(listener, std::ptr::null_mut(), std::ptr::null_mut()) };
    if fd >= 0 {
        return Ok(Some(fd));
    }
    let e = last_err();
    match e.raw_os_error() {
        Some(libc::EAGAIN) | Some(libc::EINTR) => Ok(None),
        _ => Err(e),
    }
}

/// Send one fd over a connected Unix socket (1 data byte + SCM_RIGHTS).
pub fn send_fd(sock: Fd, fd: Fd) -> io::Result<()> {
    unsafe {
        let mut byte: u8 = 0;
        let mut iov = libc::iovec {
            iov_base: &mut byte as *mut _ as *mut libc::c_void,
            iov_len: 1,
        };
        let mut cbuf = [0u8; 32]; // CMSG_SPACE(sizeof(int))
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
        msg.msg_controllen = cmsg_space(std::mem::size_of::<Fd>()) as _;

        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = cmsg_len(std::mem::size_of::<Fd>()) as _;
        std::ptr::copy_nonoverlapping(
            &fd as *const Fd as *const u8,
            libc::CMSG_DATA(cmsg),
            std::mem::size_of::<Fd>(),
        );

        loop {
            let n = libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL);
            if n >= 0 {
                return Ok(());
            }
            let e = last_err();
            match e.raw_os_error() {
                Some(libc::EINTR) => continue,
                _ => return Err(e),
            }
        }
    }
}

/// Receive passed fds. Returns the fds collected from one recvmsg, or an empty
/// vec on EAGAIN, or Err / Ok(closed) signalled via the `closed` out-param.
pub fn recv_fds(sock: Fd, out: &mut Vec<Fd>, closed: &mut bool) -> io::Result<()> {
    unsafe {
        let mut data = [0u8; 64];
        let mut iov = libc::iovec {
            iov_base: data.as_mut_ptr() as *mut libc::c_void,
            iov_len: data.len(),
        };
        let mut cbuf = [0u8; 512]; // room for many fds
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
        msg.msg_controllen = cbuf.len() as _;

        let n = libc::recvmsg(sock, &mut msg, 0);
        if n == 0 {
            *closed = true;
            return Ok(());
        }
        if n < 0 {
            let e = last_err();
            return match e.raw_os_error() {
                Some(libc::EAGAIN) | Some(libc::EINTR) => Ok(()),
                _ => Err(e),
            };
        }
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let payload = (*cmsg).cmsg_len as usize - cmsg_len(0);
                let count = payload / std::mem::size_of::<Fd>();
                let base = libc::CMSG_DATA(cmsg) as *const Fd;
                for i in 0..count {
                    out.push(std::ptr::read_unaligned(base.add(i)));
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
        Ok(())
    }
}

#[inline]
fn cmsg_space(len: usize) -> usize {
    unsafe { libc::CMSG_SPACE(len as u32) as usize }
}
#[inline]
fn cmsg_len(len: usize) -> usize {
    unsafe { libc::CMSG_LEN(len as u32) as usize }
}

// ---- epoll ----

pub struct Epoll {
    pub fd: Fd,
}

impl Epoll {
    pub fn new() -> io::Result<Self> {
        let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if fd < 0 {
            return Err(last_err());
        }
        Ok(Epoll { fd })
    }

    pub fn add(&self, fd: Fd, events: u32) -> io::Result<()> {
        let mut ev = libc::epoll_event {
            events,
            u64: fd as u64,
        };
        if unsafe { libc::epoll_ctl(self.fd, libc::EPOLL_CTL_ADD, fd, &mut ev) } < 0 {
            return Err(last_err());
        }
        Ok(())
    }

    pub fn del(&self, fd: Fd) {
        unsafe {
            libc::epoll_ctl(self.fd, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
        }
    }

    pub fn wait(&self, events: &mut [libc::epoll_event], timeout_ms: i32) -> io::Result<usize> {
        loop {
            let n = unsafe {
                libc::epoll_wait(self.fd, events.as_mut_ptr(), events.len() as i32, timeout_ms)
            };
            if n >= 0 {
                return Ok(n as usize);
            }
            let e = last_err();
            if e.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(e);
        }
    }
}

/// Read into `buf`; Ok(Some(n)) bytes, Ok(None) on EAGAIN, Ok(Some(0)) on EOF.
pub fn read(fd: Fd, buf: &mut [u8]) -> io::Result<Option<usize>> {
    loop {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n >= 0 {
            return Ok(Some(n as usize));
        }
        let e = last_err();
        match e.raw_os_error() {
            Some(libc::EAGAIN) => return Ok(None),
            Some(libc::EINTR) => continue,
            _ => return Err(e),
        }
    }
}

/// Write all of `buf`. Returns Err on a real failure (incl. peer reset).
pub fn write_all(fd: Fd, buf: &[u8]) -> io::Result<()> {
    let mut off = 0;
    while off < buf.len() {
        let n = unsafe {
            libc::send(
                fd,
                buf[off..].as_ptr() as *const libc::c_void,
                buf.len() - off,
                libc::MSG_NOSIGNAL,
            )
        };
        if n > 0 {
            off += n as usize;
            continue;
        }
        let e = last_err();
        match e.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EAGAIN) => {
                // Socket buffer full; spin briefly. Responses are tiny so this
                // is rare and short.
                continue;
            }
            _ => return Err(e),
        }
    }
    Ok(())
}

pub const EPOLLIN: u32 = libc::EPOLLIN as u32;
