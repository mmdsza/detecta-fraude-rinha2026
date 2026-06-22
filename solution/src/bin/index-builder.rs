//! Build the mmap index from references.json(.gz).
//!
//!   cargo run --release --features tools --bin index-builder -- \
//!       ../resources/references.json.gz ./index.bin
//!
//! Quantizes the 1M reference vectors to i16, splits them into the 16
//! categorical partitions, builds a kd-tree per partition (median split on the
//! widest dimension, leaf size LEAF_SIZE), and writes the binary layout that
//! `detecta::index::IndexReader` consumes.

use detecta::index::*;
use detecta::vectorize::partition_key_from_q;
use detecta::{quantize, STORE_DIM};
use std::io::Read;

const LEAF_SIZE: usize = 64;

struct Pt {
    v: [i16; STORE_DIM],
    label: u8,
}

struct BuildNode {
    left: i32,
    right: i32,
    start: u32,
    len: u32,
    min: [i16; STORE_DIM],
    max: [i16; STORE_DIM],
}

struct Builder {
    nodes: Vec<BuildNode>,
    out_points: Vec<i16>, // STORE_DIM per point
    out_labels: Vec<u8>,
}

impl Builder {
    fn bbox(pts: &[Pt]) -> ([i16; STORE_DIM], [i16; STORE_DIM]) {
        let mut mn = [i16::MAX; STORE_DIM];
        let mut mx = [i16::MIN; STORE_DIM];
        for p in pts {
            for d in 0..STORE_DIM {
                if p.v[d] < mn[d] {
                    mn[d] = p.v[d];
                }
                if p.v[d] > mx[d] {
                    mx[d] = p.v[d];
                }
            }
        }
        (mn, mx)
    }

    /// Build a subtree from `pts`, returning its node index. Consumes `pts`.
    fn build(&mut self, mut pts: Vec<Pt>) -> i32 {
        let (mn, mx) = Self::bbox(&pts);

        if pts.len() <= LEAF_SIZE {
            let start = self.out_labels.len() as u32;
            let len = pts.len() as u32;
            for p in &pts {
                self.out_points.extend_from_slice(&p.v);
                self.out_labels.push(p.label);
            }
            let idx = self.nodes.len() as i32;
            self.nodes.push(BuildNode {
                left: -1,
                right: -1,
                start,
                len,
                min: mn,
                max: mx,
            });
            return idx;
        }

        // Split on the widest dimension at its median.
        let mut split_dim = 0usize;
        let mut best_spread = -1i32;
        for d in 0..STORE_DIM {
            let spread = mx[d] as i32 - mn[d] as i32;
            if spread > best_spread {
                best_spread = spread;
                split_dim = d;
            }
        }
        let mid = pts.len() / 2;
        pts.select_nth_unstable_by_key(mid, |p| p.v[split_dim]);
        let right_pts = pts.split_off(mid);
        let left_pts = pts;

        // Reserve this node's slot before recursing so indices are stable.
        let idx = self.nodes.len() as i32;
        self.nodes.push(BuildNode {
            left: -1,
            right: -1,
            start: 0,
            len: 0,
            min: mn,
            max: mx,
        });
        let l = self.build(left_pts);
        let r = self.build(right_pts);
        self.nodes[idx as usize].left = l;
        self.nodes[idx as usize].right = r;
        idx
    }
}

fn load_partitions(path: &str) -> Vec<Vec<Pt>> {
    let f = std::fs::File::open(path).expect("open references");
    let mut buf = Vec::new();
    if path.ends_with(".gz") {
        flate2::read::GzDecoder::new(f)
            .read_to_end(&mut buf)
            .expect("decompress");
    } else {
        std::io::BufReader::new(f)
            .read_to_end(&mut buf)
            .expect("read");
    }

    let mut parts: Vec<Vec<Pt>> = (0..NPART).map(|_| Vec::new()).collect();
    let needle = b"\"vector\":[";
    let lneedle = b"\"label\":\"";
    let mut i = 0usize;
    let mut total = 0usize;
    while let Some(p) = find(&buf, needle, i) {
        let mut j = p + needle.len();
        let mut v = [0i16; STORE_DIM];
        for d in 0..14 {
            let (val, nj) = read_number(&buf, j);
            v[d] = quantize(val);
            j = nj;
        }
        let lp = find(&buf, lneedle, j).expect("label");
        let ls = lp + lneedle.len();
        let label = (buf[ls] == b'f') as u8;
        let key = partition_key_from_q(&v) as usize;
        parts[key].push(Pt { v, label });
        total += 1;
        i = ls + 1;
    }
    eprintln!("loaded {} reference vectors", total);
    parts
}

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

fn read_number(b: &[u8], mut i: usize) -> (f64, usize) {
    while i < b.len() && matches!(b[i], b' ' | b',' | b'[' | b'\n' | b'\r' | b'\t') {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        i += 1;
    }
    while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
        i += 1;
    }
    (detecta::parse::parse_f64(&b[start..i]), i)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let refs_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "../resources/references.json.gz".to_string());
    let out_path = args.get(2).cloned().unwrap_or_else(|| "./index.bin".to_string());

    let t0 = std::time::Instant::now();
    let parts = load_partitions(&refs_path);

    let mut b = Builder {
        nodes: Vec::new(),
        out_points: Vec::new(),
        out_labels: Vec::new(),
    };
    let mut roots = [-1i32; NPART];
    for (key, pts) in parts.into_iter().enumerate() {
        if pts.is_empty() {
            continue;
        }
        let n = pts.len();
        roots[key] = b.build(pts);
        eprintln!("partition {:2}: {:>7} pts, root node {}", key, n, roots[key]);
    }

    let n_points = b.out_labels.len() as u32;
    let n_nodes = b.nodes.len() as u32;
    eprintln!("nodes: {}, points: {}", n_nodes, n_points);

    // Serialize.
    let points_off = NODES_OFF + n_nodes as usize * NODE_SIZE;
    let labels_off = points_off + n_points as usize * STORE_DIM * 2;
    let total = labels_off + n_points as usize;
    let mut out = vec![0u8; total];

    out[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&(10_000u32).to_le_bytes());
    out[12..16].copy_from_slice(&n_points.to_le_bytes());
    out[16..20].copy_from_slice(&n_nodes.to_le_bytes());
    out[20..22].copy_from_slice(&14u16.to_le_bytes());
    out[22..24].copy_from_slice(&(STORE_DIM as u16).to_le_bytes());
    for k in 0..NPART {
        let o = ROOTS_OFF + k * 4;
        out[o..o + 4].copy_from_slice(&roots[k].to_le_bytes());
    }
    for (i, nd) in b.nodes.iter().enumerate() {
        let o = NODES_OFF + i * NODE_SIZE;
        out[o + N_LEFT..o + N_LEFT + 4].copy_from_slice(&nd.left.to_le_bytes());
        out[o + N_RIGHT..o + N_RIGHT + 4].copy_from_slice(&nd.right.to_le_bytes());
        out[o + N_START..o + N_START + 4].copy_from_slice(&nd.start.to_le_bytes());
        out[o + N_LEN..o + N_LEN + 4].copy_from_slice(&nd.len.to_le_bytes());
        for d in 0..STORE_DIM {
            let mo = o + N_MIN + d * 2;
            out[mo..mo + 2].copy_from_slice(&nd.min[d].to_le_bytes());
            let xo = o + N_MAX + d * 2;
            out[xo..xo + 2].copy_from_slice(&nd.max[d].to_le_bytes());
        }
    }
    for (i, &v) in b.out_points.iter().enumerate() {
        let o = points_off + i * 2;
        out[o..o + 2].copy_from_slice(&v.to_le_bytes());
    }
    out[labels_off..labels_off + n_points as usize].copy_from_slice(&b.out_labels);

    std::fs::write(&out_path, &out).expect("write index");
    eprintln!(
        "wrote {} ({:.1} MB) in {:.2?}",
        out_path,
        total as f64 / 1e6,
        t0.elapsed()
    );
}
