//! Memory-mapped, partitioned kd-tree index and exact k=5 search.
//!
//! Layout (all little-endian, fields read unaligned so the mmap needs no
//! particular alignment):
//!
//!   [Header 64B]
//!   [root_by_key : 16 x i32]          partition key (0..16) -> root node index, -1 if empty
//!   [nodes       : n_nodes x 80B]     kd-tree nodes (see NODE_* offsets)
//!   [points      : n_points x 32B]    i16 x STORE_DIM (AoS), padded dims are 0
//!   [labels      : n_points x 1B]     0 = legit, 1 = fraud
//!
//! Node (80 bytes): left:i32, right:i32, start:u32, len:u32, min:[i16;16], max:[i16;16].
//! `left < 0` marks a leaf, whose points are `[start, start+len)`.
//!
//! Search is exact: partitions are visited in increasing categorical
//! lower-bound order and pruned once their bound exceeds the running 5th-best;
//! inside a partition the kd-tree is walked nearest-child-first with AABB
//! lower-bound pruning. The leaf distance kernel is AVX2 on x86, scalar
//! elsewhere — both produce identical results (asserted in tests).

use crate::{K, STORE_DIM};
use std::path::Path;

pub const MAGIC: u32 = 0x4445_5446; // "DETF"
pub const VERSION: u32 = 1;
pub const NPART: usize = 16;
pub const NODE_SIZE: usize = 80;
pub const HEADER_SIZE: usize = 64;
pub const ROOTS_OFF: usize = HEADER_SIZE;
pub const NODES_OFF: usize = ROOTS_OFF + NPART * 4;

// Node field byte offsets.
pub const N_LEFT: usize = 0;
pub const N_RIGHT: usize = 4;
pub const N_START: usize = 8;
pub const N_LEN: usize = 12;
pub const N_MIN: usize = 16;
pub const N_MAX: usize = 48;

#[inline]
fn rd_i32(p: *const u8, off: usize) -> i32 {
    unsafe { std::ptr::read_unaligned(p.add(off) as *const i32) }
}
#[inline]
fn rd_u32(p: *const u8, off: usize) -> u32 {
    unsafe { std::ptr::read_unaligned(p.add(off) as *const u32) }
}

/// Where the index bytes actually live once `open` is done.
enum Backing {
    File(memmap2::Mmap),
    #[cfg(target_os = "linux")]
    Anon { ptr: *mut u8, len: usize },
}

#[cfg(target_os = "linux")]
impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Anon { ptr, len } = self {
            unsafe {
                libc::munmap(*ptr as *mut libc::c_void, *len);
            }
        }
    }
}

pub struct IndexReader {
    _backing: Backing,
    base: *const u8,
    roots: [i32; NPART],
    nodes: *const u8,
    points: *const i16,
    labels: *const u8,
    n_points: u32,
    n_nodes: u32,
    simd: bool,
    len: usize,
}

unsafe impl Send for IndexReader {}
unsafe impl Sync for IndexReader {}

/// Copy `len` bytes from a file mapping into anonymous, hugepage-backed,
/// mlock'd memory so the random-access search hits ~no dTLB misses and never
/// faults. Returns the new base pointer. Linux only.
#[cfg(target_os = "linux")]
unsafe fn to_hugepages(src: *const u8, len: usize) -> Option<(*mut u8, usize)> {
    const HPAGE: usize = 2 * 1024 * 1024;
    let alloc = (len + HPAGE - 1) & !(HPAGE - 1);
    let p = libc::mmap(
        std::ptr::null_mut(),
        alloc,
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
        -1,
        0,
    );
    if p == libc::MAP_FAILED {
        return None;
    }
    libc::madvise(p, alloc, libc::MADV_HUGEPAGE);
    std::ptr::copy_nonoverlapping(src, p as *mut u8, len);
    libc::mlock(p, alloc);
    libc::mprotect(p, alloc, libc::PROT_READ);
    Some((p as *mut u8, alloc))
}

impl IndexReader {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let mut opts = memmap2::MmapOptions::new();
        opts.populate();
        let map = unsafe { opts.map(&file)? };
        let base = map.as_ptr();
        if map.len() < NODES_OFF {
            return Err(inval("index too small"));
        }
        let magic = rd_u32(base, 0);
        let version = rd_u32(base, 4);
        if magic != MAGIC || version != VERSION {
            return Err(inval("bad magic/version"));
        }
        let n_points = rd_u32(base, 12);
        let n_nodes = rd_u32(base, 16);
        let mut roots = [-1i32; NPART];
        for k in 0..NPART {
            roots[k] = rd_i32(base, ROOTS_OFF + k * 4);
        }
        let nodes_off = NODES_OFF;
        let points_off = nodes_off + n_nodes as usize * NODE_SIZE;
        let labels_off = points_off + n_points as usize * STORE_DIM * 2;
        let end = labels_off + n_points as usize;
        if end != map.len() {
            return Err(inval("index size mismatch"));
        }
        let len = map.len();

        // Move the hot bytes into anonymous hugepages (default on; INDEX_HUGE=0
        // to disable). Falls back to the file mapping with mlock if that fails.
        let (backing, base): (Backing, *const u8) = {
            #[cfg(target_os = "linux")]
            {
                let want_huge = std::env::var("INDEX_HUGE").ok().as_deref() != Some("0");
                let huge = if want_huge {
                    unsafe { to_hugepages(base, len) }
                } else {
                    None
                };
                match huge {
                    Some((ptr, alen)) => (Backing::Anon { ptr, len: alen }, ptr as *const u8),
                    None => {
                        unsafe {
                            let p = base as *mut libc::c_void;
                            libc::madvise(p, len, libc::MADV_WILLNEED);
                            libc::mlock(p, len);
                        }
                        (Backing::File(map), base)
                    }
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                (Backing::File(map), base)
            }
        };

        let nodes = unsafe { base.add(nodes_off) };
        let points = unsafe { base.add(points_off) as *const i16 };
        let labels = unsafe { base.add(labels_off) };

        #[cfg(target_arch = "x86_64")]
        let simd = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let simd = false;

        Ok(IndexReader {
            _backing: backing,
            base,
            roots,
            nodes,
            points,
            labels,
            n_points,
            n_nodes,
            simd,
            len,
        })
    }

    pub fn uses_simd(&self) -> bool {
        self.simd
    }

    pub fn n_points(&self) -> u32 {
        self.n_points
    }
    pub fn n_nodes(&self) -> u32 {
        self.n_nodes
    }

    #[inline]
    fn node(&self, idx: usize) -> *const u8 {
        unsafe { self.nodes.add(idx * NODE_SIZE) }
    }

    /// Touch every page so the first real queries don't pay page faults.
    pub fn prefetch(&self) {
        let len = self.len;
        let mut acc = 0u8;
        let mut i = 0;
        while i < len {
            acc ^= unsafe { std::ptr::read_volatile(self.base.add(i)) };
            i += 4096;
        }
        std::hint::black_box(acc);
    }

    /// Exact k=5 nearest -> number of fraud neighbours (0..=5). Uses the AVX2
    /// leaf kernel when available.
    #[inline]
    pub fn fraud_count(&self, q: &[i16; STORE_DIM]) -> u8 {
        self.run(q, self.simd)
    }

    /// Same search, forced onto the scalar leaf kernel. Used by the startup
    /// self-check to confirm the SIMD kernel agrees with scalar.
    #[inline]
    pub fn fraud_count_scalar(&self, q: &[i16; STORE_DIM]) -> u8 {
        self.run(q, false)
    }

    #[inline]
    fn run(&self, q: &[i16; STORE_DIM], simd: bool) -> u8 {
        let mut h = Hits::new();

        // Visit partitions in increasing categorical lower-bound order.
        let mut order: [(usize, i64); NPART] = [(0, 0); NPART];
        for k in 0..NPART {
            order[k] = (k, partition_lb(k, q));
        }
        order.sort_unstable_by_key(|&(_, lb)| lb);

        for &(k, lb) in &order {
            if lb >= h.worst() {
                break;
            }
            let root = self.roots[k];
            if root >= 0 {
                self.descend(root, q, &mut h, simd);
            }
        }
        h.fraud_count()
    }

    /// Walk one partition's kd-tree, nearest-child-first, pruning by AABB bound.
    fn descend(&self, root: i32, q: &[i16; STORE_DIM], h: &mut Hits, simd: bool) {
        // Explicit stack of (node, lower_bound).
        let mut stack: [(i32, i64); 64] = [(0, 0); 64];
        let mut sp = 0usize;
        let mut node = root;
        let mut bound = 0i64;

        loop {
            if bound < h.worst() {
                let np = self.node(node as usize);
                let left = rd_i32(np, N_LEFT);
                if left < 0 {
                    let start = rd_u32(np, N_START) as usize;
                    let len = rd_u32(np, N_LEN) as usize;
                    self.scan_leaf(start, len, q, h, simd);
                } else {
                    let right = rd_i32(np, N_RIGHT);
                    let lb = self.node_lb(left as usize, q);
                    let rb = self.node_lb(right as usize, q);
                    let (near, near_b, far, far_b) = if lb <= rb {
                        (left, lb, right, rb)
                    } else {
                        (right, rb, left, lb)
                    };
                    if far_b < h.worst() && sp < stack.len() {
                        stack[sp] = (far, far_b);
                        sp += 1;
                    }
                    node = near;
                    bound = near_b;
                    continue;
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            let (n, b) = stack[sp];
            node = n;
            bound = b;
        }
    }

    /// Squared distance from `q` to a node's AABB (0 if inside) — a lower bound
    /// on the distance to any point under that node.
    #[inline]
    fn node_lb(&self, idx: usize, q: &[i16; STORE_DIM]) -> i64 {
        let np = self.node(idx);
        let mut lb = 0i64;
        for d in 0..STORE_DIM {
            let lo = unsafe { std::ptr::read_unaligned(np.add(N_MIN + d * 2) as *const i16) } as i64;
            let hi = unsafe { std::ptr::read_unaligned(np.add(N_MAX + d * 2) as *const i16) } as i64;
            let v = q[d] as i64;
            if v < lo {
                let e = lo - v;
                lb += e * e;
            } else if v > hi {
                let e = v - hi;
                lb += e * e;
            }
        }
        lb
    }

    #[inline]
    fn scan_leaf(&self, start: usize, len: usize, q: &[i16; STORE_DIM], h: &mut Hits, simd: bool) {
        #[cfg(target_arch = "x86_64")]
        if simd {
            unsafe { self.scan_leaf_avx2(start, len, q, h) };
            return;
        }
        let _ = simd;
        self.scan_leaf_scalar(start, len, q, h);
    }

    fn scan_leaf_scalar(&self, start: usize, len: usize, q: &[i16; STORE_DIM], h: &mut Hits) {
        for i in start..start + len {
            let p = unsafe { self.points.add(i * STORE_DIM) };
            let mut d = 0i64;
            for j in 0..STORE_DIM {
                let diff = unsafe { *p.add(j) } as i64 - q[j] as i64;
                d += diff * diff;
            }
            if d < h.worst() {
                let label = unsafe { *self.labels.add(i) };
                h.admit(d, label);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn scan_leaf_avx2(&self, start: usize, len: usize, q: &[i16; STORE_DIM], h: &mut Hits) {
        use std::arch::x86_64::*;
        // STORE_DIM == 16 -> one 256-bit register per point.
        let qv = _mm256_loadu_si256(q.as_ptr() as *const __m256i);
        for i in start..start + len {
            let p = self.points.add(i * STORE_DIM) as *const __m256i;
            let rv = _mm256_loadu_si256(p);
            let diff = _mm256_sub_epi16(rv, qv);
            // madd: 16 i16 -> 8 i32, each = sum of two adjacent squares.
            let sq = _mm256_madd_epi16(diff, diff);
            // Widen the 8 i32 to i64 and sum (max ~5.6e9 overflows i32).
            let lo = _mm256_castsi256_si128(sq);
            let hi = _mm256_extracti128_si256(sq, 1);
            let s0 = _mm256_cvtepi32_epi64(lo);
            let s1 = _mm256_cvtepi32_epi64(hi);
            let s = _mm256_add_epi64(s0, s1);
            let s_hi = _mm256_extracti128_si256(s, 1);
            let s_lo = _mm256_castsi256_si128(s);
            let t = _mm_add_epi64(s_lo, s_hi);
            let d = _mm_extract_epi64(t, 0) + _mm_extract_epi64(t, 1);
            if d < h.worst() {
                let label = *self.labels.add(i);
                h.admit(d, label);
            }
        }
    }
}

/// Running top-K by distance. Ties keep the earlier-admitted neighbour
/// (strict `<`), matching the generator's insertion.
pub struct Hits {
    dist: [i64; K],
    lab: [u8; K],
}

impl Hits {
    #[inline]
    pub fn new() -> Self {
        Hits {
            dist: [i64::MAX; K],
            lab: [0; K],
        }
    }
    #[inline]
    pub fn worst(&self) -> i64 {
        self.dist[K - 1]
    }
    #[inline]
    pub fn admit(&mut self, d: i64, l: u8) {
        if d >= self.dist[K - 1] {
            return;
        }
        let mut p = K - 1;
        while p > 0 && d < self.dist[p - 1] {
            self.dist[p] = self.dist[p - 1];
            self.lab[p] = self.lab[p - 1];
            p -= 1;
        }
        self.dist[p] = d;
        self.lab[p] = l;
    }
    #[inline]
    pub fn fraud_count(&self) -> u8 {
        self.lab.iter().copied().sum()
    }
}

impl Default for Hits {
    fn default() -> Self {
        Self::new()
    }
}

/// Minimum squared distance any point of partition `key` can have from `q`,
/// using only the dims the partition fixes (categorical). Exact lower bound.
#[inline]
pub fn partition_lb(key: usize, q: &[i16; STORE_DIM]) -> i64 {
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
            let d5 = q[5] as i64 + 10_000;
            let d6 = q[6] as i64 + 10_000;
            lb += d5 * d5 + d6 * d6;
        } else {
            lb += 10_000i64 * 10_000 + 10_000i64 * 10_000;
        }
    }
    lb
}

fn inval(msg: &'static str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg)
}
