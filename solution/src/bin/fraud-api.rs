//! Fraud-score API process. Loads the mmap index, then runs epoll worker
//! thread(s), each serving client connections passed from the load balancer.

#[cfg(target_os = "linux")]
fn main() {
    use detecta::http::Responses;
    use detecta::index::IndexReader;
    use std::path::PathBuf;

    let prefix = std::env::var("API_SOCKET_PREFIX").unwrap_or_else(|_| "/sockets/api".to_string());
    let workers: usize = std::env::var("API_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let index_path = std::env::var("INDEX_PATH").unwrap_or_else(|_| "/index/index.bin".to_string());

    let index: &'static IndexReader = match IndexReader::open(&PathBuf::from(&index_path)) {
        Ok(i) => Box::leak(Box::new(i)),
        Err(e) => {
            eprintln!("failed to open index {}: {}", index_path, e);
            std::process::exit(1);
        }
    };
    index.prefetch();
    self_check(index); // refuses to serve if the SIMD kernel disagrees with scalar
    warm_up(index);
    let responses: &'static Responses = Box::leak(Box::new(Responses::new()));

    let handles: Vec<_> = (0..workers)
        .map(|w| {
            let sock = PathBuf::from(format!("{}-w{}.sock", prefix, w));
            std::thread::Builder::new()
                .name(format!("worker-{}", w))
                .spawn(move || {
                    if let Err(e) = detecta::server::run_worker(&sock, index, responses) {
                        eprintln!("worker {} died: {}", w, e);
                        std::process::exit(1);
                    }
                })
                .expect("spawn worker")
        })
        .collect();
    for h in handles {
        let _ = h.join();
    }
}

/// On the real x86 judge the AVX2 leaf kernel runs; this Mac can't exercise it.
/// So before serving, confirm the active kernel matches scalar on a spread of
/// synthetic queries. If they ever disagree, abort rather than serve a wrong
/// answer.
#[cfg(target_os = "linux")]
fn self_check(index: &detecta::index::IndexReader) {
    use detecta::{SCALE, STORE_DIM};
    if !index.uses_simd() {
        return; // active kernel IS scalar; nothing to compare
    }
    for i in 0..20_000usize {
        let mut q = [0i16; STORE_DIM];
        for d in 0..14 {
            q[d] = ((i * 2654435761 + d * 40503) % (SCALE as usize + 1)) as i16;
        }
        if i & 1 == 0 {
            q[5] = -(SCALE as i16);
            q[6] = -(SCALE as i16);
        }
        q[9] = if i & 2 != 0 { SCALE as i16 } else { 0 };
        q[10] = if i & 4 != 0 { SCALE as i16 } else { 0 };
        q[11] = if i & 8 != 0 { SCALE as i16 } else { 0 };
        if index.fraud_count(&q) != index.fraud_count_scalar(&q) {
            eprintln!("FATAL: AVX2 leaf kernel disagrees with scalar at query {i}; refusing to serve");
            std::process::exit(2);
        }
    }
    eprintln!("self-check ok: AVX2 == scalar over 20000 queries");
}

/// Run a batch of synthetic queries to fault in the hot pages and let the
/// branch predictors settle before the load test starts.
#[cfg(target_os = "linux")]
fn warm_up(index: &detecta::index::IndexReader) {
    use detecta::{SCALE, STORE_DIM};
    let count: usize = std::env::var("API_WARMUP_QUERIES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let mut acc = 0u8;
    for i in 0..count {
        let mut q = [0i16; STORE_DIM];
        for d in 0..14 {
            q[d] = ((i * 131 + d * 977) % (SCALE as usize + 1)) as i16;
        }
        if i & 1 == 0 {
            q[5] = -(SCALE as i16);
            q[6] = -(SCALE as i16);
        }
        if i & 2 != 0 {
            q[9] = SCALE as i16;
        }
        if i & 4 != 0 {
            q[10] = SCALE as i16;
        }
        if i & 8 != 0 {
            q[11] = SCALE as i16;
        }
        acc ^= index.fraud_count(&q);
    }
    std::hint::black_box(acc);
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("fraud-api requires Linux (epoll + SCM_RIGHTS); run it in the Docker image.");
    std::process::exit(1);
}
