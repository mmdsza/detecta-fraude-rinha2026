//! Round-robin load balancer. Accepts TCP on :9999 and hands each connection's
//! fd to one of the API workers via SCM_RIGHTS — it never reads request bodies
//! or makes any decision, so it needs almost no CPU. Linux only.

#[cfg(target_os = "linux")]
fn main() {
    use detecta::net::*;
    use std::path::PathBuf;

    let port: u16 = std::env::var("LB_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9999);
    let backlog: i32 = std::env::var("LB_BACKLOG")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let api_sockets: Vec<PathBuf> = std::env::var("API_SOCKETS")
        .unwrap_or_else(|_| "/sockets/api1-w0.sock,/sockets/api2-w0.sock".to_string())
        .split(',')
        .map(|s| PathBuf::from(s.trim()))
        .collect();

    // Connect to every API worker, retrying until they are up.
    let mut conns: Vec<Fd> = api_sockets.iter().map(|p| connect_retry(p)).collect();

    let listener = tcp_listener(port, backlog).expect("tcp listener");
    let ep = Epoll::new().expect("epoll");
    ep.add(listener, EPOLLIN).expect("epoll add");
    eprintln!("lb listening on :{} -> {} api workers", port, conns.len());

    let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; 256];
    let mut rr = 0usize;
    loop {
        let n = match ep.wait(&mut events, -1) {
            Ok(n) => n,
            Err(_) => continue,
        };
        for _ in 0..n {
            while let Ok(Some(client)) = accept(listener) {
                let mut delivered = false;
                for _ in 0..conns.len() {
                    let target = rr % conns.len();
                    rr += 1;
                    if send_fd(conns[target], client).is_ok() {
                        delivered = true;
                        break;
                    }
                    // Reconnect a broken worker connection and retry.
                    close(conns[target]);
                    conns[target] = connect_retry(&api_sockets[target]);
                    if send_fd(conns[target], client).is_ok() {
                        delivered = true;
                        break;
                    }
                }
                // The API owns the connection now (or we failed to deliver).
                close(client);
                let _ = delivered;
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn connect_retry(path: &std::path::Path) -> detecta::net::Fd {
    use std::time::Duration;
    loop {
        match detecta::net::unix_connect(path) {
            Ok(fd) => return fd,
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("lb requires Linux (epoll + SCM_RIGHTS); run it in the Docker image.");
    std::process::exit(1);
}
