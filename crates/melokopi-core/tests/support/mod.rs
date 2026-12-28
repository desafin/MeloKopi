//! Shared by the integration tests: loading fixtures recorded from the Python reference
//! (`tools/fixtures/make_fixtures.py`) and generating the signals they describe.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use melokopi_core::RawNote;
use melokopi_core::timeline::{Grid, TickNote};
use serde::Deserialize;
use serde::de::DeserializeOwned;

/// Where the fixtures are: `tests/fixtures`, or the folder named by `MELOKOPI_FIXTURES` when a
/// larger set was generated for a wider comparison.
pub fn fixture_path(name: &str) -> PathBuf {
    match std::env::var_os("MELOKOPI_FIXTURES") {
        Some(folder) => PathBuf::from(folder).join(name),
        None => Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join(name),
    }
}

/// Load the fixture `name`.
pub fn fixture<T: DeserializeOwned>(name: &str) -> T {
    let path = fixture_path(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("cannot parse {}: {error}", path.display()))
}

/// The integer in -32768..=32767 at position `index` of the noise sequence `seed`.
/// The same counter-based generator (SplitMix64) as `noise` in the fixture script.
pub fn noise(seed: u64, index: u64) -> i64 {
    let mut z = seed.wrapping_add(index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 48) as i64 - 32768
}

/// White noise whose level changes from segment to segment, as `signal` in the fixture
/// script. `segments` are `(samples, level)`; level 1024 is full scale.
pub fn signal(seed: u64, segments: &[(usize, i64)]) -> Vec<f32> {
    let mut samples = Vec::with_capacity(segments.iter().map(|(count, _)| count).sum());
    for &(count, level) in segments {
        for _ in 0..count {
            let value = noise(seed, samples.len() as u64) * level;
            samples.push((value as f64 / f64::from(1u32 << 25)) as f32);
        }
    }
    samples
}

/// A sine tone, as in the Python tests: `(amplitude * sin(2 pi f t)).astype(float32)`.
pub fn tone(rate: u32, seconds: f64, amplitude: f64, frequency: f64) -> Vec<f32> {
    let count = (seconds * f64::from(rate)) as usize;
    (0..count)
        .map(|i| {
            let t = i as f64 / f64::from(rate);
            (amplitude * (2.0 * std::f64::consts::PI * frequency * t).sin()) as f32
        })
        .collect()
}

pub fn silence(rate: u32, seconds: f64) -> Vec<f32> {
    vec![0.0; (seconds * f64::from(rate)) as usize]
}

/// `np.linspace(start, stop, count)`.
pub fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    let mut values: Vec<f64> = (0..count).map(|i| i as f64 * step + start).collect();
    values[count - 1] = stop;
    values
}

/// Running sums, like `np.cumsum`.
pub fn cumsum(values: &[f64]) -> Vec<f64> {
    let mut total = 0.0;
    values
        .iter()
        .map(|value| {
            total += value;
            total
        })
        .collect()
}

/// A grid as the fixtures write it down.
#[derive(Debug, Clone, Deserialize)]
pub struct GridSpec {
    pub bpm: f64,
    pub origin: f64,
    pub beats_per_bar: u32,
    pub changes: Vec<(i64, f64)>,
}

impl GridSpec {
    pub fn build(&self) -> Grid {
        Grid::new(
            self.bpm,
            self.origin,
            self.beats_per_bar,
            self.changes.clone(),
        )
        .expect("the fixture holds a valid grid")
    }

    pub fn of(grid: &Grid) -> Self {
        Self {
            bpm: grid.bpm(),
            origin: grid.origin(),
            beats_per_bar: grid.beats_per_bar(),
            changes: grid.changes().to_vec(),
        }
    }
}

pub fn raw_notes(notes: &[(f64, f64, f64)]) -> Vec<RawNote> {
    notes
        .iter()
        .map(|&(start, end, pitch)| RawNote::new(start, end, pitch))
        .collect()
}

pub fn tick_notes(notes: &[(i64, i64, u8)]) -> Vec<TickNote> {
    notes
        .iter()
        .map(|&(position, duration, tone)| TickNote::new(position, duration, tone))
        .collect()
}

/// Whether two floats are the same number, down to the last bit (and the sign of zero).
pub fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

pub fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

/// Collects mismatches so that a failing test shows all of them, not just the first.
#[derive(Default)]
pub struct Report {
    checks: usize,
    failures: Vec<String>,
}

impl Report {
    pub fn check(&mut self, ok: bool, describe: impl FnOnce() -> String) {
        self.checks += 1;
        if !ok {
            self.failures.push(describe());
        }
    }

    pub fn exact(&mut self, what: &str, got: f64, want: f64) {
        self.check(same(got, want), || {
            format!("{what}: got {got:?}, the reference has {want:?}")
        });
    }

    pub fn equal<T: PartialEq + std::fmt::Debug>(&mut self, what: &str, got: T, want: T) {
        self.check(got == want, || {
            format!("{what}: got {got:?}, the reference has {want:?}")
        });
    }

    pub fn finish(self) {
        assert!(self.checks > 0, "nothing was compared");
        if !self.failures.is_empty() {
            let shown: Vec<&str> = self.failures.iter().take(25).map(String::as_str).collect();
            panic!(
                "{} of {} comparisons differ from the Python reference:\n{}",
                self.failures.len(),
                self.checks,
                shown.join("\n")
            );
        }
    }
}
