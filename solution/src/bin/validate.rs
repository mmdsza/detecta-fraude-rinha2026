//! Correctness oracle. Builds the quantized, partitioned reference set from the
//! real references.json.gz, then runs EXACT k=5 nearest-neighbour search for
//! every entry of the official test-data.json and compares against the
//! `expected_approved` / `expected_fraud_score` the challenge ships.
//!
//! This is the reliability gate: it must report 0 (or vanishingly few)
//! mismatches before any optimization work. The search here is intentionally
//! the simplest exact algorithm (partition + categorical lower-bound pruning,
//! scalar brute force inside a partition) so it doubles as the ground-truth
//! reference for the optimized index/search.
//!
//! Usage:
//!   cargo run --release --features tools --bin validate -- \
//!       ../resources/references.json.gz ../test/test-data.json [--limit N]

use detecta::parse::{parse_f64, parse_payload};
use detecta::vectorize::{partition_key_from_q, vectorize_q};
use detecta::{K, STORE_DIM};
use std::io::Read;
use std::time::Instant;

const NPART: usize = 16;

struct Refs {
    data: Vec<Vec<i16>>,   // [NPART] -> count * STORE_DIM
    data_f: Vec<Vec<f32>>, // [NPART] -> count * 14, raw values for the f64 ground truth
    labels: Vec<Vec<u8>>,  // [NPART] -> count (0 legit, 1 fraud)
    counts: Vec<usize>,
    // Flat, ORIGINAL FILE ORDER — for replicating the C oracle's brute force.
    flat_vf: Vec<f32>, // total * 14
    flat_lab: Vec<u8>, // total
    total: usize,
}

/// Exact replica of the generator's knn_classify: brute force over every
/// reference in original file order, strict-`<` insertion (so ties keep the
/// EARLIER index). Full f64 distance. This is the literal oracle.
fn knn_oracle(refs: &Refs, qf: &[f64; 14]) -> u8 {
    let mut dists = [f64::INFINITY; K];
    let mut idxs = [usize::MAX; K];
    let v = &refs.flat_vf;
    for i in 0..refs.total {
        let base = i * 14;
        let mut d = 0f64;
        for j in 0..14 {
            let diff = qf[j] - v[base + j] as f64;
            d += diff * diff;
        }
        for j in 0..K {
            if d < dists[j] {
                let mut k = K - 1;
                while k > j {
                    dists[k] = dists[k - 1];
                    idxs[k] = idxs[k - 1];
                    k -= 1;
                }
                dists[j] = d;
                idxs[j] = i;
                break;
            }
        }
    }
    let mut fraud = 0u8;
    for j in 0..K {
        if idxs[j] != usize::MAX && refs.flat_lab[idxs[j]] == 1 {
            fraud += 1;
        }
    }
    fraud
}

fn load_refs(path: &str) -> Refs {
    let f = std::fs::File::open(path).expect("open references.json.gz");
    let mut gz = flate2::read::GzDecoder::new(f);
    let mut buf = Vec::new();
    gz.read_to_end(&mut buf).expect("decompress references");
    eprintln!("decompressed references: {} bytes", buf.len());

    let mut data: Vec<Vec<i16>> = (0..NPART).map(|_| Vec::new()).collect();
    let mut data_f: Vec<Vec<f32>> = (0..NPART).map(|_| Vec::new()).collect();
    let mut labels: Vec<Vec<u8>> = (0..NPART).map(|_| Vec::new()).collect();
    let mut flat_vf: Vec<f32> = Vec::new();
    let mut flat_lab: Vec<u8> = Vec::new();

    let needle = b"\"vector\":[";
    let lneedle = b"\"label\":\"";
    let mut i = 0usize;
    let mut total = 0usize;
    while let Some(p) = find(&buf, needle, i) {
        let mut j = p + needle.len();
        let mut q = [0i16; STORE_DIM];
        let mut qf = [0f32; 14];
        for d in 0..14 {
            let (val, nj) = read_number(&buf, j);
            q[d] = detecta::quantize(val);
            qf[d] = val as f32;
            j = nj;
        }
        let lp = find(&buf, lneedle, j).expect("label after vector");
        let ls = lp + lneedle.len();
        let label = if buf[ls] == b'f' { 1u8 } else { 0u8 }; // "fraud" vs "legit"
        let key = partition_key_from_q(&q) as usize;
        data[key].extend_from_slice(&q);
        data_f[key].extend_from_slice(&qf);
        labels[key].push(label);
        flat_vf.extend_from_slice(&qf);
        flat_lab.push(label);
        total += 1;
        i = ls + 1;
    }
    let counts: Vec<usize> = labels.iter().map(|l| l.len()).collect();
    eprintln!("loaded {} reference vectors", total);
    eprintln!("partition sizes:");
    for k in 0..NPART {
        if counts[k] > 0 {
            eprintln!(
                "  key {:2} (online={} card={} unknown={} hasLast={}) -> {}",
                k,
                k & 1,
                (k >> 1) & 1,
                (k >> 2) & 1,
                (k >> 3) & 1,
                counts[k]
            );
        }
    }
    Refs { data, data_f, labels, counts, flat_vf, flat_lab, total }
}

/// Full-precision (f64) ground-truth k=5 NN -> fraud count. No quantization
/// anywhere: query is full precision, references are their raw values.
fn knn_fraud_count_f64(refs: &Refs, qf: &[f64; 14], qkey: usize) -> u8 {
    let mut dist = [f64::INFINITY; K];
    let mut lab = [0u8; K];
    // Reuse the quantized partition lower bound logic via a float version.
    let mut order: [(usize, f64); NPART] = [(0, 0.0); NPART];
    for k in 0..NPART {
        order[k] = (k, partition_lb_f(k, qf, qkey));
    }
    order.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    for &(k, lb) in &order {
        if lb >= dist[K - 1] {
            break;
        }
        let cnt = refs.counts[k];
        let data = &refs.data_f[k];
        let labs = &refs.labels[k];
        for i in 0..cnt {
            let base = i * 14;
            let mut d = 0f64;
            for j in 0..14 {
                let diff = qf[j] - data[base + j] as f64;
                d += diff * diff;
            }
            if d < dist[K - 1] {
                let mut p = K - 1;
                while p > 0 && d < dist[p - 1] {
                    dist[p] = dist[p - 1];
                    lab[p] = lab[p - 1];
                    p -= 1;
                }
                dist[p] = d;
                lab[p] = labs[i];
            }
        }
    }
    lab.iter().copied().sum()
}

/// Float categorical lower bound (mirrors `partition_lb` in real units).
#[inline]
fn partition_lb_f(key: usize, qf: &[f64; 14], _qkey: usize) -> f64 {
    let mut lb = 0f64;
    for (d, bit) in [(9usize, 1usize), (10, 2), (11, 4)] {
        let pv = if key & bit != 0 { 1.0 } else { 0.0 };
        let diff = qf[d] - pv;
        lb += diff * diff;
    }
    let p_has_last = key & 8 != 0;
    let q_has_last = qf[5] >= 0.0;
    if p_has_last != q_has_last {
        if q_has_last {
            let d5 = qf[5] + 1.0;
            let d6 = qf[6] + 1.0;
            lb += d5 * d5 + d6 * d6;
        } else {
            lb += 2.0;
        }
    }
    lb
}

#[inline]
fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if hay.len() < needle.len() {
        return None;
    }
    let last = hay.len() - needle.len();
    let mut i = from;
    while i <= last {
        if &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Read one JSON number, skipping leading separators (`[ , whitespace`).
fn read_number(b: &[u8], mut i: usize) -> (f64, usize) {
    while i < b.len()
        && matches!(b[i], b' ' | b',' | b'[' | b'\n' | b'\r' | b'\t')
    {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        i += 1;
    }
    while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
        i += 1;
    }
    (parse_f64(&b[start..i]), i)
}

/// Categorical lower bound: the minimum squared distance any point of
/// partition `key` can have from `q`, considering only the dims the partition
/// fixes. Exact and cheap; prunes whole partitions.
#[inline]
fn partition_lb(key: usize, q: &[i16; STORE_DIM]) -> i64 {
    let mut lb = 0i64;
    for (d, bit) in [(9usize, 1usize), (10, 2), (11, 4)] {
        let pv: i64 = if key & bit != 0 { 10_000 } else { 0 };
        let diff = q[d] as i64 - pv;
        lb += diff * diff;
    }
    let p_has_last = key & 8 != 0;
    let q_has_last = q[5] >= 0;
    if p_has_last != q_has_last {
        if q_has_last {
            // partition points carry the -10000 sentinel at dims 5,6.
            let d5 = q[5] as i64 + 10_000;
            let d6 = q[6] as i64 + 10_000;
            lb += d5 * d5 + d6 * d6;
        } else {
            // q carries the sentinel; partition values are >= 0, min diff 10000.
            lb += 10_000i64 * 10_000 + 10_000i64 * 10_000;
        }
    }
    lb
}

#[inline]
fn insert_best(dist: &mut [i64; K], lab: &mut [u8; K], d: i64, l: u8) {
    if d >= dist[K - 1] {
        return;
    }
    let mut p = K - 1;
    while p > 0 && d < dist[p - 1] {
        dist[p] = dist[p - 1];
        lab[p] = lab[p - 1];
        p -= 1;
    }
    dist[p] = d;
    lab[p] = l;
}

fn scan_partition(refs: &Refs, key: usize, q: &[i16; STORE_DIM], dist: &mut [i64; K], lab: &mut [u8; K]) {
    let cnt = refs.counts[key];
    let data = &refs.data[key];
    let labs = &refs.labels[key];
    for i in 0..cnt {
        let base = i * STORE_DIM;
        let mut d = 0i64;
        for j in 0..14 {
            let diff = q[j] as i64 - data[base + j] as i64;
            d += diff * diff;
        }
        if d < dist[K - 1] {
            insert_best(dist, lab, d, labs[i]);
        }
    }
}

/// Exact nearest single reference -> (distance, partition key, index in partition).
fn nearest(refs: &Refs, q: &[i16; STORE_DIM]) -> (i64, usize, usize) {
    let mut best = i64::MAX;
    let mut bk = 0usize;
    let mut bi = 0usize;
    let mut order: [(usize, i64); NPART] = [(0, 0); NPART];
    for k in 0..NPART {
        order[k] = (k, partition_lb(k, q));
    }
    order.sort_unstable_by_key(|&(_, lb)| lb);
    for &(k, lb) in &order {
        if lb >= best {
            break;
        }
        let cnt = refs.counts[k];
        let data = &refs.data[k];
        for i in 0..cnt {
            let base = i * STORE_DIM;
            let mut d = 0i64;
            for j in 0..14 {
                let diff = q[j] as i64 - data[base + j] as i64;
                d += diff * diff;
            }
            if d < best {
                best = d;
                bk = k;
                bi = i;
            }
        }
    }
    (best, bk, bi)
}

/// Per-dimension error profile: for a sample of queries, find the true nearest
/// reference and accumulate squared per-dim differences. A systematically wrong
/// vectorization dim shows up as a dominant column.
fn diagnose(refs: &Refs, entries: &[serde_json::Value], n: usize) {
    let mut sumsq = [0i64; 14];
    let mut maxabs = [0i64; 14];
    let mut nonzero = [0usize; 14];
    let mut near0 = 0usize;
    let mut shown = 0;
    for e in entries.iter().take(n) {
        let bytes = serde_json::to_vec(&e["request"]).unwrap();
        let p = match parse_payload(&bytes) {
            Some(p) => p,
            None => continue,
        };
        let q = vectorize_q(&p);
        let (dist, bk, bi) = nearest(refs, &q);
        if dist <= 4 {
            near0 += 1;
        }
        let base = bi * STORE_DIM;
        let refv = &refs.data[bk][base..base + STORE_DIM];
        for d in 0..14 {
            let diff = (q[d] as i64 - refv[d] as i64).abs();
            sumsq[d] += diff * diff;
            if diff > maxabs[d] {
                maxabs[d] = diff;
            }
            if diff > 1 {
                nonzero[d] += 1;
            }
        }
        if shown < 4 {
            shown += 1;
            eprintln!("query id={} nearest dist={}", e["request"]["id"], dist);
            eprintln!("   q  = {:?}", &q[..14]);
            eprintln!("   ref= {:?}", &refv[..14]);
        }
    }
    eprintln!("\n=== per-dim error profile over {} queries ===", n);
    eprintln!("queries with near-zero nearest dist (<=4): {} / {}", near0, n);
    let names = [
        "amount", "installments", "amt/avg", "hour", "weekday", "min_last", "km_last",
        "km_home", "txcount", "online", "card", "unknown", "mcc", "merch_avg",
    ];
    eprintln!("{:>3} {:>12} {:>14} {:>10} {:>10}", "dim", "name", "mean_sq_err", "max_abs", "n_diff>1");
    for d in 0..14 {
        eprintln!(
            "{:>3} {:>12} {:>14.1} {:>10} {:>10}",
            d,
            names[d],
            sumsq[d] as f64 / n as f64,
            maxabs[d],
            nonzero[d]
        );
    }
}

/// Build a query vector with an experimental rule for the timing dim (5).
/// `mode` selects how minutes-since-last is computed; everything else matches
/// the production vectorizer. Used by the sweep to recover the organizer's
/// convention from the fixed reference vectors.
fn variant_q(p: &detecta::parse::RawPayload<'_>, mode: u8) -> [i16; STORE_DIM] {
    let mut q = vectorize_q(p);
    if p.has_last_tx {
        let req = p.requested_at.epoch_seconds / 60;
        let last = p.last_tx_at.epoch_seconds / 60;
        let req_tod = req.rem_euclid(1440);
        let last_tod = last.rem_euclid(1440);
        let minutes: f64 = match mode {
            0 => (req - last) as f64,                         // raw date diff (current)
            1 => (req - last).rem_euclid(1440) as f64,        // wrap into a day
            2 => (req_tod - last_tod).abs() as f64,           // time-of-day abs diff
            3 => (last - req).rem_euclid(1440) as f64,        // reverse wrap
            4 => (req - last).unsigned_abs() as f64,          // |date diff|
            _ => (req - last) as f64,
        };
        let v = (minutes / 1440.0).clamp(0.0, 1.0);
        q[5] = detecta::quantize(v);
    }
    q
}

/// Validate the mmap IndexReader: it must (a) match the scalar brute-force
/// exactly and (b) reproduce the oracle, while being fast. Latency is measured
/// single-threaded (the real per-query cost). NOTE: on arm64 this exercises the
/// scalar leaf kernel; the AVX2 kernel runs in the x86 production image.
fn validate_index(refs: &Refs, entries: &[serde_json::Value], n: usize, index_path: &str) {
    use detecta::index::IndexReader;
    let reader = IndexReader::open(std::path::Path::new(index_path)).expect("open index");
    reader.prefetch();
    eprintln!(
        "index: {} points, {} nodes",
        reader.n_points(),
        reader.n_nodes()
    );

    // Pre-serialize the raw request bytes (what the socket would deliver) so the
    // timed loop measures only the real server compute, not JSON re-encoding.
    let payloads: Vec<Vec<u8>> = entries
        .iter()
        .take(n)
        .map(|e| serde_json::to_vec(&e["request"]).unwrap())
        .collect();

    let mut vs_oracle = 0usize;
    let mut vs_scalar = 0usize;
    let mut search_lat: Vec<u64> = Vec::with_capacity(n);
    let mut full_lat: Vec<u64> = Vec::with_capacity(n);
    for (e, bytes) in entries.iter().take(n).zip(&payloads) {
        // Full per-request server compute: parse + vectorize + search.
        let t0 = Instant::now();
        let p = parse_payload(bytes).unwrap();
        let q = vectorize_q(&p);
        let t1 = Instant::now();
        let frauds = reader.fraud_count(&q);
        let now = Instant::now();
        search_lat.push((now - t1).as_nanos() as u64);
        full_lat.push((now - t0).as_nanos() as u64);

        let scalar = knn_fraud_count(refs, &q);
        if frauds != scalar {
            vs_scalar += 1;
        }
        let exp = (e["expected_fraud_score"].as_f64().unwrap() * 5.0).round() as u8;
        if frauds != exp {
            vs_oracle += 1;
        }
    }
    search_lat.sort_unstable();
    full_lat.sort_unstable();
    let pct = |v: &[u64], p: f64| v[((v.len() as f64 * p) as usize).min(v.len() - 1)] as f64 / 1000.0;
    println!("\n================ INDEX VALIDATION ================");
    println!("entries:                  {}", n);
    println!("disagreements vs scalar:  {}  (must be 0 -> index is exact)", vs_scalar);
    println!(
        "disagreements vs oracle:  {}  ({:.4}%)",
        vs_oracle,
        100.0 * vs_oracle as f64 / n as f64
    );
    println!("--- single-thread compute latency, NO network ({} kernel) ---",
        if reader.uses_simd() { "AVX2" } else { "scalar" });
    println!(
        "  search only : p50 {:.2}us  p90 {:.2}us  p99 {:.2}us  p99.9 {:.2}us  max {:.2}us",
        pct(&search_lat, 0.50), pct(&search_lat, 0.90), pct(&search_lat, 0.99),
        pct(&search_lat, 0.999), *search_lat.last().unwrap() as f64 / 1000.0
    );
    println!(
        "  parse+vec+search: p50 {:.2}us  p90 {:.2}us  p99 {:.2}us  p99.9 {:.2}us  max {:.2}us",
        pct(&full_lat, 0.50), pct(&full_lat, 0.90), pct(&full_lat, 0.99),
        pct(&full_lat, 0.999), *full_lat.last().unwrap() as f64 / 1000.0
    );
    println!("==================================================");

    // CI gate: the index must agree with scalar exactly, and reproduce the
    // (consistent) oracle within the scoring tolerance.
    let oracle_tol = (n / 1000).max(1); // <=0.1% — well inside the ε floor
    if vs_scalar != 0 {
        eprintln!("FAIL: AVX2/index disagrees with scalar brute force ({vs_scalar})");
        std::process::exit(1);
    }
    if vs_oracle > oracle_tol {
        eprintln!("FAIL: {vs_oracle} oracle mismatches exceed tolerance {oracle_tol}");
        std::process::exit(1);
    }
    println!("PASS: index exact vs scalar; {vs_oracle} oracle mismatches (<= {oracle_tol})");
}

/// Mismatch broken down by expected score and by has-last-transaction. A wrong
/// references version corrupts even robust unanimous (score 0 / 1) cases.
fn analyze(refs: &Refs, entries: &[serde_json::Value], n: usize, use_f64: bool) {
    eprintln!("analyze using {} distance", if use_f64 { "f64 full-precision" } else { "i16 quantized" });
    let mut by_score_tot = [0usize; 6];
    let mut by_score_mis = [0usize; 6];
    let mut haslast_tot = 0usize;
    let mut haslast_mis = 0usize;
    let mut nolast_tot = 0usize;
    let mut nolast_mis = 0usize;
    // confusion of (my fraud count) vs (expected fraud count)
    let mut confusion = [[0usize; 6]; 6];

    for e in entries.iter().take(n) {
        let bytes = serde_json::to_vec(&e["request"]).unwrap();
        let p = match parse_payload(&bytes) {
            Some(p) => p,
            None => continue,
        };
        let frauds = if use_f64 {
            let vf = detecta::vectorize::vectorize_f64(&p);
            let mut qf = [0f64; 14];
            qf.copy_from_slice(&vf);
            knn_fraud_count_f64(refs, &qf, 0) as usize
        } else {
            let q = vectorize_q(&p);
            knn_fraud_count(refs, &q) as usize
        };
        let exp = (e["expected_fraud_score"].as_f64().unwrap() * 5.0).round() as usize;
        let mis = frauds != exp;
        by_score_tot[exp] += 1;
        if mis {
            by_score_mis[exp] += 1;
        }
        confusion[exp][frauds.min(5)] += 1;
        if e["request"]["last_transaction"].is_null() {
            nolast_tot += 1;
            if mis {
                nolast_mis += 1;
            }
        } else {
            haslast_tot += 1;
            if mis {
                haslast_mis += 1;
            }
        }
    }

    eprintln!("\n=== mismatch by expected fraud count ===");
    for s in 0..6 {
        if by_score_tot[s] > 0 {
            eprintln!(
                "  expected {}/5 ({:.1}): {:>6} entries, {:>6} mismatched ({:>6.2}%)",
                s,
                s as f64 / 5.0,
                by_score_tot[s],
                by_score_mis[s],
                100.0 * by_score_mis[s] as f64 / by_score_tot[s] as f64
            );
        }
    }
    eprintln!("\n=== mismatch by last_transaction presence ===");
    eprintln!(
        "  has last_tx: {:>6} entries, {:>6} mismatched ({:.2}%)",
        haslast_tot,
        haslast_mis,
        100.0 * haslast_mis as f64 / haslast_tot.max(1) as f64
    );
    eprintln!(
        "  null last_tx:{:>6} entries, {:>6} mismatched ({:.2}%)",
        nolast_tot,
        nolast_mis,
        100.0 * nolast_mis as f64 / nolast_tot.max(1) as f64
    );
    eprintln!("\n=== confusion matrix (rows = expected count, cols = my count) ===");
    eprint!("       ");
    for c in 0..6 {
        eprint!("{:>7}", c);
    }
    eprintln!();
    for r in 0..6 {
        eprint!("  e={}: ", r);
        for c in 0..6 {
            eprint!("{:>7}", confusion[r][c]);
        }
        eprintln!();
    }
}

fn sweep(refs: &Refs, entries: &[serde_json::Value], n: usize) {
    eprintln!("sweeping timing-dim conventions over {} queries...", n);
    for mode in 0..=4u8 {
        let mut approve_mis = 0usize;
        let mut score_mis = 0usize;
        for e in entries.iter().take(n) {
            let bytes = serde_json::to_vec(&e["request"]).unwrap();
            let p = match parse_payload(&bytes) {
                Some(p) => p,
                None => continue,
            };
            let q = variant_q(&p, mode);
            let frauds = knn_fraud_count(refs, &q);
            let approved = frauds < 3;
            let score = frauds as f64 / 5.0;
            if approved != e["expected_approved"].as_bool().unwrap() {
                approve_mis += 1;
            }
            if (score - e["expected_fraud_score"].as_f64().unwrap()).abs() > 1e-9 {
                score_mis += 1;
            }
        }
        let label = match mode {
            0 => "raw date diff (current)",
            1 => "(req-last) mod 1440",
            2 => "|tod(req)-tod(last)|",
            3 => "(last-req) mod 1440",
            4 => "|date diff|",
            _ => "?",
        };
        eprintln!(
            "  mode {} {:<26} approved_mis {:>5} ({:>6.3}%)  score_mis {:>5} ({:>6.3}%)",
            mode,
            label,
            approve_mis,
            100.0 * approve_mis as f64 / n as f64,
            score_mis,
            100.0 * score_mis as f64 / n as f64
        );
    }
}

/// Exact k=5 NN -> number of fraud neighbours (0..=5).
fn knn_fraud_count(refs: &Refs, q: &[i16; STORE_DIM]) -> u8 {
    let mut dist = [i64::MAX; K];
    let mut lab = [0u8; K];

    let mut order: [(usize, i64); NPART] = [(0, 0); NPART];
    for k in 0..NPART {
        order[k] = (k, partition_lb(k, q));
    }
    order.sort_unstable_by_key(|&(_, lb)| lb);

    for &(k, lb) in &order {
        if lb >= dist[K - 1] {
            break;
        }
        if refs.counts[k] == 0 {
            continue;
        }
        scan_partition(refs, k, q, &mut dist, &mut lab);
    }
    lab.iter().copied().sum()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let refs_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "../resources/references.json.gz".to_string());
    let test_path = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "../test/test-data.json".to_string());
    let limit = args
        .iter()
        .position(|a| a == "--limit")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok());

    let t0 = Instant::now();
    let refs = load_refs(&refs_path);
    eprintln!("index built in {:.2?}", t0.elapsed());

    let raw = std::fs::read(&test_path).expect("read test-data.json");
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("parse test-data.json");
    let entries = doc["entries"].as_array().expect("entries array");
    let n = limit.map(|l| l.min(entries.len())).unwrap_or(entries.len());

    if args.iter().any(|a| a == "--diagnose") {
        diagnose(&refs, entries, n.min(3000));
        return;
    }
    if args.iter().any(|a| a == "--sweep") {
        sweep(&refs, entries, n.min(8000));
        return;
    }
    if args.iter().any(|a| a == "--analyze") {
        analyze(&refs, entries, n, args.iter().any(|a| a == "--f64"));
        return;
    }
    if let Some(ip) = args.iter().position(|a| a == "--index").and_then(|i| args.get(i + 1)) {
        validate_index(&refs, entries, n, ip);
        return;
    }
    if args.iter().any(|a| a == "--oracle") {
        let m = n.min(limit.unwrap_or(3000));
        eprintln!("replicating C oracle (flat brute force, file order) on {} entries...", m);
        let nthreads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4);
        let chunk = m.div_ceil(nthreads);
        let t1 = Instant::now();
        let mis: usize = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for t in 0..nthreads {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(m);
                if lo >= hi { break; }
                let refs = &refs;
                let entries = &entries;
                handles.push(s.spawn(move || {
                    let mut mis = 0usize;
                    for e in &entries[lo..hi] {
                        let bytes = serde_json::to_vec(&e["request"]).unwrap();
                        let p = parse_payload(&bytes).unwrap();
                        let vf = detecta::vectorize::vectorize_f64(&p);
                        let mut qf = [0f64; 14];
                        qf.copy_from_slice(&vf);
                        let frauds = knn_oracle(refs, &qf);
                        let exp = (e["expected_fraud_score"].as_f64().unwrap() * 5.0).round() as u8;
                        if frauds != exp { mis += 1; }
                    }
                    mis
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        println!(
            "ORACLE REPLICA: {}/{} mismatched ({:.4}%) in {:.2?}",
            mis, m, 100.0 * mis as f64 / m as f64, t1.elapsed()
        );
        return;
    }
    eprintln!("running {} of {} test entries", n, entries.len());

    let nthreads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4);
    let chunk = n.div_ceil(nthreads);

    let t1 = Instant::now();
    let results: Vec<(usize, usize, usize, Vec<String>)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..nthreads {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n);
            if lo >= hi {
                break;
            }
            let refs = &refs;
            let entries = &entries;
            handles.push(s.spawn(move || {
                let mut approve_mis = 0usize;
                let mut score_mis = 0usize;
                let mut tested = 0usize;
                let mut examples = Vec::new();
                for e in &entries[lo..hi] {
                    let req = &e["request"];
                    let bytes = serde_json::to_vec(req).unwrap();
                    let p = match parse_payload(&bytes) {
                        Some(p) => p,
                        None => {
                            approve_mis += 1;
                            if examples.len() < 5 {
                                examples.push(format!("PARSE FAIL: {}", String::from_utf8_lossy(&bytes)));
                            }
                            continue;
                        }
                    };
                    let q = vectorize_q(&p);
                    let frauds = knn_fraud_count(refs, &q);
                    let score = frauds as f64 / 5.0;
                    let approved = frauds < 3;
                    let exp_app = e["expected_approved"].as_bool().unwrap();
                    let exp_score = e["expected_fraud_score"].as_f64().unwrap();
                    tested += 1;
                    if approved != exp_app {
                        approve_mis += 1;
                    }
                    if (score - exp_score).abs() > 1e-9 {
                        score_mis += 1;
                        if examples.len() < 8 {
                            examples.push(format!(
                                "score got {:.1} exp {:.1} (approved got {} exp {}) id={}",
                                score, exp_score, approved, exp_app, req["id"]
                            ));
                        }
                    }
                }
                (tested, approve_mis, score_mis, examples)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut tested = 0;
    let mut approve_mis = 0;
    let mut score_mis = 0;
    let mut examples = Vec::new();
    for (t, a, sc, ex) in results {
        tested += t;
        approve_mis += a;
        score_mis += sc;
        for e in ex {
            if examples.len() < 12 {
                examples.push(e);
            }
        }
    }
    let elapsed = t1.elapsed();

    println!("\n================ VALIDATION ================");
    println!("tested entries:        {}", tested);
    println!("approved mismatches:   {}", approve_mis);
    println!("fraud_score mismatches:{}", score_mis);
    println!(
        "detection error rate:  {:.6}% (approved), {:.6}% (score)",
        100.0 * approve_mis as f64 / tested as f64,
        100.0 * score_mis as f64 / tested as f64
    );
    println!(
        "search throughput:     {:.0} queries/s ({:.3?} total, {:.2?}/query)",
        tested as f64 / elapsed.as_secs_f64(),
        elapsed,
        elapsed / tested.max(1) as u32
    );
    if !examples.is_empty() {
        println!("\nexample mismatches:");
        for e in &examples {
            println!("  {}", e);
        }
    }
    println!("============================================");
    if approve_mis == 0 && score_mis == 0 {
        println!("PERFECT: 0 detection errors against the official oracle.");
    }
}
