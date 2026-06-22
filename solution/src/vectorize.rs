//! Transaction payload -> 14-dim feature vector, per DETECTION_RULES.md.

use crate::consts::*;
use crate::parse::{merchant_known, RawPayload};
use crate::{quantize, DIM, STORE_DIM};

#[inline(always)]
fn clamp01(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// Compute the raw [0,1] (or -1 sentinel) feature vector. Kept around as the
/// human-readable reference used by the validation oracle and tests.
pub fn vectorize_f64(p: &RawPayload<'_>) -> [f64; DIM] {
    let mut v = [0.0f64; DIM];
    v[0] = clamp01(p.amount / MAX_AMOUNT);
    v[1] = clamp01(p.installments as f64 / MAX_INSTALLMENTS);

    let ratio = if p.customer_avg_amount > 0.0 {
        p.amount / p.customer_avg_amount
    } else {
        f64::INFINITY
    };
    v[2] = clamp01(ratio / AMOUNT_VS_AVG_RATIO);

    v[3] = p.requested_at.hour as f64 / 23.0;
    v[4] = p.requested_at.weekday as f64 / 6.0;

    if p.has_last_tx {
        // Generator: difftime(req, last) / 60.0 -> fractional minutes.
        let minutes = (p.requested_at.epoch_seconds - p.last_tx_at.epoch_seconds) as f64 / 60.0;
        v[5] = clamp01(minutes / MAX_MINUTES);
        v[6] = clamp01(p.last_tx_km / MAX_KM);
    } else {
        v[5] = -1.0;
        v[6] = -1.0;
    }

    v[7] = clamp01(p.km_from_home / MAX_KM);
    v[8] = clamp01(p.tx_count_24h as f64 / MAX_TX_COUNT_24H);
    v[9] = if p.is_online { 1.0 } else { 0.0 };
    v[10] = if p.card_present { 1.0 } else { 0.0 };
    v[11] = if merchant_known(p.known_merchants, p.merchant_id) {
        0.0
    } else {
        1.0
    };
    v[12] = mcc_risk_lookup(p.merchant_mcc);
    v[13] = clamp01(p.merchant_avg_amount / MAX_MERCHANT_AVG_AMOUNT);
    v
}

/// Quantized query vector, padded to STORE_DIM (extra lanes are 0 and never
/// affect distance since reference vectors are padded with 0 too).
#[inline]
pub fn vectorize_q(p: &RawPayload<'_>) -> [i16; STORE_DIM] {
    let v = vectorize_f64(p);
    let mut q = [0i16; STORE_DIM];
    for d in 0..DIM {
        q[d] = quantize(v[d]);
    }
    q
}

/// The four categorical bits that define a partition. A mismatch in any of them
/// adds a fixed, large distance, so the exact nearest neighbour is almost
/// always within the query's own partition.
#[inline]
pub fn partition_key_from_q(q: &[i16; STORE_DIM]) -> u8 {
    let online = (q[9] != 0) as u8;
    let card = (q[10] != 0) as u8;
    let unknown = (q[11] != 0) as u8;
    let has_last = (q[5] >= 0) as u8; // sentinel -1 means "no history"
    online | (card << 1) | (unknown << 2) | (has_last << 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_payload;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn legit_example_matches_reference_vector() {
        // First entry of resources/example-references.json is this transaction.
        let s = br#"{
          "id": "tx-1329056812",
          "transaction": { "amount": 41.12, "installments": 2, "requested_at": "2026-03-11T18:45:53Z" },
          "customer": { "avg_amount": 82.24, "tx_count_24h": 3, "known_merchants": ["MERC-003","MERC-016"] },
          "merchant": { "id": "MERC-016", "mcc": "5411", "avg_amount": 60.25 },
          "terminal": { "is_online": false, "card_present": true, "km_from_home": 29.23 },
          "last_transaction": null
        }"#;
        let p = parse_payload(s).unwrap();
        let v = vectorize_f64(&p);
        assert!(approx(v[0], 0.004112, 1e-6));
        assert!(approx(v[1], 2.0 / 12.0, 1e-6));
        assert!(approx(v[2], 0.05, 1e-6));
        assert!(approx(v[3], 18.0 / 23.0, 1e-6));
        assert!(approx(v[4], 2.0 / 6.0, 1e-6));
        assert_eq!(v[5], -1.0);
        assert_eq!(v[6], -1.0);
        assert!(approx(v[7], 0.02923, 1e-6));
        assert!(approx(v[8], 0.15, 1e-6));
        assert_eq!(v[9], 0.0);
        assert_eq!(v[10], 1.0);
        assert_eq!(v[11], 0.0);
        assert!(approx(v[12], 0.15, 1e-9));
        assert!(approx(v[13], 0.006025, 1e-9));
    }

    #[test]
    fn unknown_merchant_and_mcc_default() {
        let s = br#"{"id":"x","transaction":{"amount":1,"installments":1,"requested_at":"2026-03-11T00:00:00Z"},"customer":{"avg_amount":1,"tx_count_24h":0,"known_merchants":["MERC-001"]},"merchant":{"id":"MERC-068","mcc":"9999","avg_amount":1},"terminal":{"is_online":false,"card_present":true,"km_from_home":1},"last_transaction":null}"#;
        let p = parse_payload(s).unwrap();
        let v = vectorize_f64(&p);
        assert_eq!(v[11], 1.0); // unknown merchant
        assert_eq!(v[12], 0.5); // default mcc risk
    }
}
