//! detecta — from-scratch Rinha de Backend 2026 fraud-detection backend.
//!
//! Spec (verified against the real dataset + the official 50k-entry oracle):
//!   POST /fraud-score -> {approved, fraud_score}
//!   Build a 14-dim vector, find the k=5 nearest reference vectors (Euclidean),
//!   fraud_score = frauds/5, approved = fraud_score < 0.6.
//!
//! Everything downstream works in i16 quantized space (scale 10000). The
//! reference vectors carry at most 4 decimals, so the quantization is lossless
//! for them; query vectors round to the nearest 1e-4.

#![allow(clippy::needless_range_loop)]

pub mod consts;
pub mod date;
pub mod http;
pub mod index;
pub mod parse;
pub mod vectorize;

#[cfg(target_os = "linux")]
pub mod net;
#[cfg(target_os = "linux")]
pub mod server;

/// Number of semantic feature dimensions.
pub const DIM: usize = 14;
/// Dimensions are padded to this width in the index so a leaf block packs
/// cleanly into SIMD lanes (14 -> 16, two zero pads that never affect distance
/// because both query and reference are zero there).
pub const STORE_DIM: usize = 16;
/// Neighbours consulted for the vote.
pub const K: usize = 5;
/// Fixed-point scale. 1.0 -> 10000.
pub const SCALE: f64 = 10_000.0;
pub const SCALE_I: i16 = 10_000;

/// A transaction approves when fewer than this many of the K neighbours are
/// fraud: frauds/5 < 0.6  <=>  frauds <= 2  <=>  frauds < 3.
pub const APPROVE_IF_FRAUD_LT: u8 = 3;

/// Quantized query/reference vector (semantic dims only; index stores STORE_DIM).
pub type QVec = [i16; DIM];

/// Map a feature value into i16 fixed point.
///
/// Inputs are either a clamped [0,1] value or exactly the `-1` "no history"
/// sentinel, so the only outputs are `-10000`, `0..=10000`.
#[inline(always)]
pub fn quantize(v: f64) -> i16 {
    if v <= -1.0 {
        return -SCALE_I;
    }
    if v <= 0.0 {
        return 0;
    }
    if v >= 1.0 {
        return SCALE_I;
    }
    (v * SCALE).round() as i16
}

/// fraud_score string fragment for a given fraud count (0..=5). Used to map the
/// neighbour vote straight onto one of the six possible response bodies.
#[inline(always)]
pub fn fraud_count_to_score_tenths(frauds: u8) -> u8 {
    // 0,1,2,3,4,5 -> 0.0,0.2,0.4,0.6,0.8,1.0  -> store as 0,2,4,6,8,10 (tenths)
    frauds * 2
}
