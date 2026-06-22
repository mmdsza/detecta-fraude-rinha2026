//! Minimal ISO-8601 date handling. Payloads use `YYYY-MM-DDTHH:MM:SSZ` (UTC).
//! Years range widely in the test data (2018 .. 2027), so weekday must be
//! computed from the proleptic Gregorian calendar, not a lookup table.
//!
//! We only ever need: hour-of-day, weekday (Mon=0..Sun=6), and a minute count
//! to subtract two timestamps. Seconds are intentionally dropped — the
//! reference dataset's "minutes since last transaction" is whole-minute based.

#[derive(Clone, Copy, Debug)]
pub struct DateParts {
    pub hour: u8,
    /// Monday=0 .. Sunday=6.
    pub weekday: u8,
    /// Seconds since the Unix epoch (UTC). The generator computes
    /// minutes-since-last as `difftime(req, last) / 60.0`, i.e. fractional
    /// minutes that include seconds, so we keep second resolution here.
    pub epoch_seconds: i64,
}

#[inline]
fn d2(b: &[u8], i: usize) -> i64 {
    (b[i] - b'0') as i64 * 10 + (b[i + 1] - b'0') as i64
}

#[inline]
fn d4(b: &[u8], i: usize) -> i64 {
    (b[i] - b'0') as i64 * 1000
        + (b[i + 1] - b'0') as i64 * 100
        + (b[i + 2] - b'0') as i64 * 10
        + (b[i + 3] - b'0') as i64
}

/// Howard Hinnant's `days_from_civil`: days since 1970-01-01 for a proleptic
/// Gregorian (y, m, d). Valid for the full range of years we see.
#[inline]
pub fn days_from_civil(mut y: i64, m: i64, d: i64) -> i64 {
    y -= (m <= 2) as i64;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = (m + if m > 2 { -3 } else { 9 }) as i64; // Mar=0..Feb=11
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146097 + doe - 719468
}

/// Parse the fixed-width prefix. Returns None if it is too short or malformed
/// at the digit positions we read.
#[inline]
pub fn parse_iso(b: &[u8]) -> Option<DateParts> {
    if b.len() < 19 {
        return None;
    }
    // Cheap shape guard on the separators we rely on.
    if b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let year = d4(b, 0);
    let month = d2(b, 5);
    let day = d2(b, 8);
    let hour = d2(b, 11);
    let minute = d2(b, 14);
    let second = d2(b, 17);

    let days = days_from_civil(year, month, day);
    // 1970-01-01 is a Thursday. Hinnant weekday: 0=Sun..6=Sat. Shift to Mon=0.
    let wd_sun0 = (((days % 7) + 4 + 7) % 7) as u8; // 0=Sun
    let weekday = (wd_sun0 + 6) % 7; // Mon=0..Sun=6

    Some(DateParts {
        hour: hour as u8,
        weekday,
        epoch_seconds: days * 86_400 + hour * 3600 + minute * 60 + second,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_weekdays() {
        // 2026-03-11 is a Wednesday -> Mon=0 => 2.
        assert_eq!(parse_iso(b"2026-03-11T18:45:53Z").unwrap().weekday, 2);
        // 1970-01-01 Thursday -> 3.
        assert_eq!(parse_iso(b"1970-01-01T00:00:00Z").unwrap().weekday, 3);
        // 2000-01-01 Saturday -> 5.
        assert_eq!(parse_iso(b"2000-01-01T00:00:00Z").unwrap().weekday, 5);
    }

    #[test]
    fn hour_and_second_diff() {
        let a = parse_iso(b"2026-03-11T20:23:35Z").unwrap();
        let b = parse_iso(b"2026-03-11T14:58:35Z").unwrap();
        assert_eq!(a.hour, 20);
        // 5h25m = 325 min = 19500 s.
        assert_eq!(a.epoch_seconds - b.epoch_seconds, 19_500);
    }
}
