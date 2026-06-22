//! Hand-rolled, allocation-free scanner for the fraud-score payload.
//!
//! The payload is small (~400 bytes) and its shape is fixed, but field *order*
//! is not guaranteed and some key names collide across objects (`avg_amount`
//! and `id` appear in two objects). So we scope: find each top-level object's
//! brace span first, then pull sub-keys from within that span. Quoted key
//! tokens (`"amount"`) never occur inside any value, which makes scoped lookup
//! unambiguous.
//!
//! Correctness of this parser is cross-checked against serde_json over all
//! 50k official payloads in the `validate` tool.

use crate::date::{parse_iso, DateParts};

#[derive(Debug)]
pub struct RawPayload<'a> {
    pub amount: f64,
    pub installments: u32,
    pub requested_at: DateParts,
    pub customer_avg_amount: f64,
    pub tx_count_24h: u32,
    /// Raw bytes of the `known_merchants` array (including brackets), for
    /// membership scanning without allocating.
    pub known_merchants: &'a [u8],
    pub merchant_id: &'a [u8],
    pub merchant_mcc: &'a [u8],
    pub merchant_avg_amount: f64,
    pub is_online: bool,
    pub card_present: bool,
    pub km_from_home: f64,
    pub has_last_tx: bool,
    pub last_tx_at: DateParts,
    pub last_tx_km: f64,
}

#[inline]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

/// Find the quoted token `"tok"` in `hay` and return the index of its opening
/// quote. Allocation-free.
#[inline]
fn find_quoted(hay: &[u8], tok: &[u8]) -> Option<usize> {
    let tl = tok.len();
    if hay.len() < tl + 2 {
        return None;
    }
    let mut i = 0;
    while i + tl + 1 < hay.len() {
        if hay[i] == b'"' && hay[i + tl + 1] == b'"' && &hay[i + 1..i + 1 + tl] == tok {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Given the bytes of an object and a key, return the index of the value start
/// (first non-ws byte after the `:`). Matches the `"key"` token then a colon.
/// Allocation-free.
fn member<'a>(obj: &'a [u8], key: &[u8]) -> Option<usize> {
    let tl = key.len();
    let mut i = 0;
    while i + tl + 1 < obj.len() {
        if obj[i] == b'"' && obj[i + tl + 1] == b'"' && &obj[i + 1..i + 1 + tl] == key {
            let after = skip_ws(obj, i + tl + 2);
            if after < obj.len() && obj[after] == b':' {
                return Some(skip_ws(obj, after + 1));
            }
        }
        i += 1;
    }
    None
}

/// Span (start..=end inclusive of closing delimiter) of a `{...}`, `[...]`, or
/// `"..."` value beginning at `start`. Returns the index just past the value.
fn value_end(b: &[u8], start: usize) -> usize {
    match b.get(start).copied() {
        Some(b'{') => match_bracket(b, start, b'{', b'}'),
        Some(b'[') => match_bracket(b, start, b'[', b']'),
        Some(b'"') => string_end(b, start),
        _ => {
            // number / bool / null token
            let mut i = start;
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                i += 1;
            }
            i
        }
    }
}

fn match_bracket(b: &[u8], start: usize, open: u8, close: u8) -> usize {
    let mut depth = 0i32;
    let mut i = start;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
        } else if c == b'"' {
            in_str = true;
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return i + 1;
            }
        }
        i += 1;
    }
    b.len()
}

fn string_end(b: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return i + 1,
            _ => i += 1,
        }
    }
    b.len()
}

/// Contents of a `"..."` value at `start` (without the quotes).
#[inline]
fn str_value(b: &[u8], start: usize) -> &[u8] {
    let end = string_end(b, start);
    &b[start + 1..end.saturating_sub(1)]
}

#[inline]
fn f64_value(b: &[u8], start: usize) -> f64 {
    let end = value_end(b, start);
    parse_f64(&b[start..end])
}

#[inline]
fn u32_value(b: &[u8], start: usize) -> u32 {
    let end = value_end(b, start);
    let mut n = 0u32;
    for &c in &b[start..end] {
        if c.is_ascii_digit() {
            n = n * 10 + (c - b'0') as u32;
        }
    }
    n
}

#[inline]
fn bool_value(b: &[u8], start: usize) -> bool {
    b.get(start) == Some(&b't')
}

/// Tiny dependency-free float parser for the magnitudes we see (no exponents).
pub fn parse_f64(s: &[u8]) -> f64 {
    let mut i = 0;
    let mut neg = false;
    if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut int_part = 0.0f64;
    while i < s.len() && s[i].is_ascii_digit() {
        int_part = int_part * 10.0 + (s[i] - b'0') as f64;
        i += 1;
    }
    let mut val = int_part;
    if i < s.len() && s[i] == b'.' {
        i += 1;
        let mut frac = 0.0f64;
        let mut scale = 1.0f64;
        while i < s.len() && s[i].is_ascii_digit() {
            frac = frac * 10.0 + (s[i] - b'0') as f64;
            scale *= 10.0;
            i += 1;
        }
        val += frac / scale;
    }
    if neg {
        -val
    } else {
        val
    }
}

/// Does the `known_merchants` array contain `id` exactly? Scans for the quoted
/// token; flanking quotes prevent prefix collisions ("MERC-1" vs "MERC-16").
pub fn merchant_known(known_merchants: &[u8], id: &[u8]) -> bool {
    find_quoted(known_merchants, id).is_some()
}

pub fn parse_payload(buf: &[u8]) -> Option<RawPayload<'_>> {
    let tx_s = member(buf, b"transaction")?;
    let tx = &buf[tx_s..value_end(buf, tx_s)];
    let cust_s = member(buf, b"customer")?;
    let cust = &buf[cust_s..value_end(buf, cust_s)];
    let merch_s = member(buf, b"merchant")?;
    let merch = &buf[merch_s..value_end(buf, merch_s)];
    let term_s = member(buf, b"terminal")?;
    let term = &buf[term_s..value_end(buf, term_s)];

    let amount = f64_value(tx, member(tx, b"amount")?);
    let installments = u32_value(tx, member(tx, b"installments")?);
    let requested_at = parse_iso(str_value(tx, member(tx, b"requested_at")?))?;

    let customer_avg_amount = f64_value(cust, member(cust, b"avg_amount")?);
    let tx_count_24h = u32_value(cust, member(cust, b"tx_count_24h")?);
    let km_s = member(cust, b"known_merchants")?;
    let known_merchants = &cust[km_s..value_end(cust, km_s)];

    let merchant_id = str_value(merch, member(merch, b"id")?);
    let merchant_mcc = str_value(merch, member(merch, b"mcc")?);
    let merchant_avg_amount = f64_value(merch, member(merch, b"avg_amount")?);

    let is_online = bool_value(term, member(term, b"is_online")?);
    let card_present = bool_value(term, member(term, b"card_present")?);
    let km_from_home = f64_value(term, member(term, b"km_from_home")?);

    // last_transaction: object or null (or absent).
    let (has_last_tx, last_tx_at, last_tx_km) = match member(buf, b"last_transaction") {
        Some(lt_s) if buf.get(lt_s) == Some(&b'{') => {
            let lt = &buf[lt_s..value_end(buf, lt_s)];
            let at = member(lt, b"timestamp").and_then(|p| parse_iso(str_value(lt, p)));
            let km = member(lt, b"km_from_current").map(|p| f64_value(lt, p));
            match (at, km) {
                (Some(at), Some(km)) => (true, at, km),
                _ => (false, requested_at, 0.0),
            }
        }
        _ => (false, requested_at, 0.0),
    };

    Some(RawPayload {
        amount,
        installments,
        requested_at,
        customer_avg_amount,
        tx_count_24h,
        known_merchants,
        merchant_id,
        merchant_mcc,
        merchant_avg_amount,
        is_online,
        card_present,
        km_from_home,
        has_last_tx,
        last_tx_at,
        last_tx_km,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEGIT: &[u8] = br#"{
      "id": "tx-1329056812",
      "transaction": { "amount": 41.12, "installments": 2, "requested_at": "2026-03-11T18:45:53Z" },
      "customer": { "avg_amount": 82.24, "tx_count_24h": 3, "known_merchants": ["MERC-003","MERC-016"] },
      "merchant": { "id": "MERC-016", "mcc": "5411", "avg_amount": 60.25 },
      "terminal": { "is_online": false, "card_present": true, "km_from_home": 29.23 },
      "last_transaction": null
    }"#;

    #[test]
    fn parses_scoped_fields() {
        let p = parse_payload(LEGIT).unwrap();
        assert!((p.amount - 41.12).abs() < 1e-9);
        assert_eq!(p.installments, 2);
        assert!((p.customer_avg_amount - 82.24).abs() < 1e-9);
        assert_eq!(p.tx_count_24h, 3);
        assert_eq!(p.merchant_id, b"MERC-016");
        assert_eq!(p.merchant_mcc, b"5411");
        assert!((p.merchant_avg_amount - 60.25).abs() < 1e-9);
        assert!(!p.is_online);
        assert!(p.card_present);
        assert!((p.km_from_home - 29.23).abs() < 1e-9);
        assert!(!p.has_last_tx);
        // merchant is in the known list -> "known".
        assert!(merchant_known(p.known_merchants, p.merchant_id));
        assert!(!merchant_known(p.known_merchants, b"MERC-999"));
    }

    #[test]
    fn parses_last_transaction() {
        let s = br#"{"id":"x","transaction":{"amount":1,"installments":1,"requested_at":"2026-03-11T20:23:35Z"},"customer":{"avg_amount":1,"tx_count_24h":0,"known_merchants":[]},"merchant":{"id":"A","mcc":"5411","avg_amount":1},"terminal":{"is_online":false,"card_present":true,"km_from_home":1},"last_transaction":{"timestamp":"2026-03-11T14:58:35Z","km_from_current":18.8626479774}}"#;
        let p = parse_payload(s).unwrap();
        assert!(p.has_last_tx);
        assert_eq!(
            p.requested_at.epoch_seconds - p.last_tx_at.epoch_seconds,
            19_500
        );
        assert!((p.last_tx_km - 18.8626479774).abs() < 1e-9);
    }
}
