//! Arithmetic that gives the same results, bit for bit, as the Python and NumPy calls the
//! reference implementation used.
//!
//! MeloKopi was first written in Python. Its grid fitting and file writers make many small
//! decisions (is this beat on the grid, is this tempo steady, which way does 62.5 round), so
//! the port keeps the reference's rounding and summation order instead of "something close".
//! `tools/fixtures/make_fixtures.py` records what the reference computes, and the tests compare
//! against it.

use std::cmp::Ordering;

/// Python's `round(x)`: the nearest integer, halves going to the even neighbour.
pub(crate) fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Python's `round(x, digits)`: the float nearest to the correctly rounded decimal.
///
/// Like Python, this rounds the exact binary value, so `round(2.675, 2)` is 2.67, and an exact
/// half such as 0.125 goes to the even digit.
pub(crate) fn round_digits(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}")
        .parse()
        .expect("a formatted float parses back")
}

/// Python's `repr(float)`: the shortest decimal that reads back as the same float, in fixed
/// notation from 1e-4 up to 1e16 and in exponent notation outside of that.
pub(crate) fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let (digits, exponent) = shortest_digits(x.abs());
    let count = digits.len() as i32;
    let point = exponent + 1; // position of the decimal point within the digits

    let mut text = String::new();
    if x.is_sign_negative() {
        text.push('-');
    }
    if !(-4..16).contains(&exponent) {
        text.push_str(&digits[..1]);
        if count > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }
        text.push('e');
        text.push(if exponent < 0 { '-' } else { '+' });
        text.push_str(&format!("{:02}", exponent.abs()));
    } else if point <= 0 {
        text.push_str("0.");
        text.extend(std::iter::repeat_n('0', (-point) as usize));
        text.push_str(&digits);
    } else if point >= count {
        text.push_str(&digits);
        text.extend(std::iter::repeat_n('0', (point - count) as usize));
        text.push_str(".0");
    } else {
        text.push_str(&digits[..point as usize]);
        text.push('.');
        text.push_str(&digits[point as usize..]);
    }
    text
}

/// Significant digits and decimal exponent of a finite, non-negative float in scientific
/// notation: 128.0 is `("128", 2)`.
fn scientific_digits(x: f64, digits: usize) -> (String, i32) {
    let text = format!("{:.*e}", digits - 1, x);
    let (mantissa, exponent) = text.split_once('e').expect("exponent format has an e");
    (
        mantissa.chars().filter(|c| *c != '.').collect(),
        exponent.parse().expect("the exponent is an integer"),
    )
}

/// The shortest digits that read back as `x`, and their decimal exponent.
///
/// Rust already produces these, with one difference from Python: when two candidates of that
/// length are equally close to `x`, Rust takes the upper one and Python the one whose last
/// digit is even. That only happens to floats with very few digits after the point and about
/// 16 before it, such as 1000000000000000.25, which Python writes as ...0.2 and Rust as ...0.3.
fn shortest_digits(x: f64) -> (String, i32) {
    let text = format!("{x:e}");
    let (mantissa, exponent) = text.split_once('e').expect("exponent format has an e");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().expect("the exponent is an integer");

    // A tie needs `x` to be exactly the shorter digits followed by a 5.
    let (longer, longer_exponent) = scientific_digits(x, digits.len() + 1);
    if longer.ends_with('5') && longer_exponent == exponent {
        // 767 digits hold any float exactly.
        let (exact, _) = scientific_digits(x, 767);
        let lower = &longer[..digits.len()];
        let lower_is_even = lower.as_bytes()[lower.len() - 1] % 2 == 0;
        if exact.trim_end_matches('0') == longer && lower_is_even && lower != digits {
            let candidate = format!("{}.{}e{exponent}", &lower[..1], &lower[1..]);
            if candidate.parse::<f64>() == Ok(x) {
                return (lower.to_owned(), exponent);
            }
        }
    }
    (digits, exponent)
}

/// The sum NumPy computes for a float64 array (`np.sum`, and the numerator of `np.mean`).
///
/// NumPy adds in eight interleaved lanes and splits long arrays in halves ("pairwise
/// summation"). A plain running sum rounds differently in the last bits.
pub(crate) fn pairwise_sum(values: &[f64]) -> f64 {
    let count = values.len();
    if count < 8 {
        let mut sum = 0.0;
        for value in values {
            sum += value;
        }
        return sum;
    }
    if count <= 128 {
        let mut lanes = [0.0f64; 8];
        lanes.copy_from_slice(&values[..8]);
        let whole = count - count % 8;
        let mut i = 8;
        while i < whole {
            for (lane, value) in lanes.iter_mut().zip(&values[i..i + 8]) {
                *lane += value;
            }
            i += 8;
        }
        let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for value in &values[whole..] {
            sum += value;
        }
        return sum;
    }
    let mut half = count / 2;
    half -= half % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// `np.mean` of a float64 array. NaN for an empty one.
pub(crate) fn mean(values: &[f64]) -> f64 {
    pairwise_sum(values) / values.len() as f64
}

/// `np.median`: the middle value, or the mean of the two middle values. NaN when empty.
pub(crate) fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let count = sorted.len();
    match count {
        0 => f64::NAN,
        _ if count % 2 == 1 => sorted[count / 2],
        _ => (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0,
    }
}

/// Python's and NumPy's `a % b` for floats: the result takes the sign of `b`.
pub(crate) fn floor_mod(a: f64, b: f64) -> f64 {
    let remainder = a % b;
    if b == 0.0 {
        return remainder;
    }
    if remainder != 0.0 {
        if (b < 0.0) != (remainder < 0.0) {
            remainder + b
        } else {
            remainder
        }
    } else {
        0.0f64.copysign(b)
    }
}

/// `np.linspace(start, stop, count)` with the end point included.
pub(crate) fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![start];
    }
    let divisions = (count - 1) as f64;
    let delta = stop - start;
    let step = delta / divisions;
    let mut values: Vec<f64> = (0..count)
        .map(|i| {
            let i = i as f64;
            // NumPy multiplies by the step, except when the step underflows to zero.
            let offset = if step == 0.0 {
                i / divisions * delta
            } else {
                i * step
            };
            offset + start
        })
        .collect();
    values[count - 1] = stop;
    values
}

/// Index of the first smallest value, like `np.argmin`.
pub(crate) fn argmin(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, value) in values.iter().enumerate() {
        if *value < values[best] {
            best = i;
        }
    }
    best
}

/// The value seen most often and how often, like `Counter(values).most_common(1)[0]`: among
/// equally frequent values the one that appeared first wins.
pub(crate) fn most_common(values: impl IntoIterator<Item = i64>) -> Option<(i64, usize)> {
    let mut counts: Vec<(i64, usize)> = Vec::new();
    for value in values {
        match counts.iter_mut().find(|(seen, _)| *seen == value) {
            Some((_, count)) => *count += 1,
            None => counts.push((value, 1)),
        }
    }
    let mut best: Option<(i64, usize)> = None;
    for entry in counts {
        if best.is_none_or(|(_, count)| entry.1 > count) {
            best = Some(entry);
        }
    }
    best
}

/// Order for sorting floats the way `sorted()` and `np.sort` do when no NaN is involved.
pub(crate) fn float_order(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_follows_python() {
        assert_eq!(round_half_even(0.5), 0);
        assert_eq!(round_half_even(1.5), 2);
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(-0.5), 0);
        assert_eq!(round_half_even(-1.5), -2);
        assert_eq!(round_digits(2.675, 2), 2.67); // the float 2.675 lies just below the half
        assert_eq!(round_digits(0.125, 2), 0.12); // an exact half goes to the even digit
        assert_eq!(round_digits(0.375, 2), 0.38);
        assert_eq!(round_digits(93.4871, 2), 93.49);
        assert_eq!(round_digits(0.0625, 3), 0.062);
    }

    #[test]
    fn repr_follows_python() {
        for (value, text) in [
            (128.0, "128.0"),
            (96.5, "96.5"),
            (0.1, "0.1"),
            (123456.789, "123456.789"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (1e100, "1e+100"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (-2.5, "-2.5"),
            (1e15 + 0.25, "1000000000000000.2"), // a tie between ...0.2 and ...0.3
            (1e15 + 0.75, "1000000000000000.8"),
            (0.25, "0.25"),
            (5e-324, "5e-324"),
        ] {
            assert_eq!(float_repr(value), text);
        }
    }

    #[test]
    fn modulo_takes_the_sign_of_the_divisor() {
        assert_eq!(floor_mod(2.75, 1.0), 0.75);
        assert_eq!(floor_mod(-0.25, 1.0), 0.75);
        assert_eq!(floor_mod(3.0, 1.0), 0.0);
    }

    #[test]
    fn most_common_prefers_the_first_seen() {
        assert_eq!(most_common([3, 4, 4, 3]), Some((3, 2)));
        assert_eq!(most_common([3, 4, 4]), Some((4, 2)));
        assert_eq!(most_common([]), None);
    }

    /// What Python and NumPy compute, recorded by `tools/fixtures/make_fixtures.py`.
    #[derive(serde::Deserialize)]
    struct Numbers {
        round_digits: Vec<(f64, usize, f64)>,
        repr: Vec<(f64, String)>,
        round_int: Vec<(f64, i64)>,
        sums: Vec<Sums>,
        linspace: Vec<Space>,
        r#mod: Vec<(f64, f64, f64)>,
    }

    #[derive(serde::Deserialize)]
    struct Sums {
        seed: u64,
        count: u64,
        sum: f64,
        mean: Option<f64>,
        median: Option<f64>,
    }

    #[derive(serde::Deserialize)]
    struct Space {
        start: f64,
        stop: f64,
        count: usize,
        values: Vec<(usize, f64)>,
    }

    fn numbers() -> Numbers {
        // `MELOKOPI_FIXTURES` names a folder with a larger set, as in `tests/support`.
        let path = match std::env::var_os("MELOKOPI_FIXTURES") {
            Some(folder) => std::path::PathBuf::from(folder).join("numbers.json"),
            None => concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/numbers.json").into(),
        };
        let text = std::fs::read_to_string(path).expect("the fixture can be read");
        serde_json::from_str(&text).expect("the fixture is valid JSON")
    }

    /// The same number down to the last bit, zero keeping its sign.
    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits()
    }

    /// As `noise` in the fixture script and in `tests/support`.
    fn noise(seed: u64, index: u64) -> i64 {
        let mut z = seed.wrapping_add(index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 48) as i64 - 32768
    }

    #[test]
    fn rounding_matches_the_reference() {
        let numbers = numbers();
        assert!(numbers.round_digits.len() > 300);
        for (value, digits, want) in numbers.round_digits {
            let got = round_digits(value, digits);
            assert!(
                same(got, want),
                "round({value:?}, {digits}): got {got:?}, Python has {want:?}"
            );
        }
        for (value, want) in numbers.round_int {
            assert_eq!(round_half_even(value), want, "round({value:?})");
        }
    }

    #[test]
    fn repr_matches_the_reference() {
        let numbers = numbers();
        assert!(numbers.repr.len() > 150);
        for (value, want) in numbers.repr {
            assert_eq!(float_repr(value), want);
        }
    }

    #[test]
    fn sums_match_the_reference() {
        let numbers = numbers();
        assert!(numbers.sums.iter().any(|case| case.count > 10_000));
        for case in numbers.sums {
            let values: Vec<f64> = (0..case.count)
                .map(|i| (noise(case.seed, i) * (i as i64 % 7 + 1)) as f64 / 32768.0)
                .collect();
            let count = case.count;
            assert!(
                same(pairwise_sum(&values), case.sum),
                "sum of {count} values"
            );
            if let Some(want) = case.mean {
                assert!(same(mean(&values), want), "mean of {count} values");
            }
            if let Some(want) = case.median {
                assert!(same(median(&values), want), "median of {count} values");
            }
        }
    }

    #[test]
    fn linspace_and_modulo_match_the_reference() {
        let numbers = numbers();
        for case in numbers.linspace {
            let values = linspace(case.start, case.stop, case.count);
            assert_eq!(values.len(), case.count);
            for (index, want) in case.values {
                let got = values[index];
                assert!(
                    same(got, want),
                    "linspace({:?}, {:?}, {})[{index}]: got {got:?}, NumPy has {want:?}",
                    case.start,
                    case.stop,
                    case.count
                );
            }
        }
        for (a, b, want) in numbers.r#mod {
            let got = floor_mod(a, b);
            assert!(
                same(got, want),
                "{a:?} % {b:?}: got {got:?}, NumPy has {want:?}"
            );
        }
    }
}
