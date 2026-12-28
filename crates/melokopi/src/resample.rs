//! Sample-rate conversion.
//!
//! A band-limited (windowed-sinc) resampler for whole recordings. Every output sample is the
//! input filtered by a low-pass whose cutoff sits just below the lower of the two Nyquist
//! frequencies. The output starts at the same instant as the input and has no delay.

use std::f64::consts::PI;

// The three numbers below are chosen so that the filter is the one the SoX resampler (soxr)
// uses at its "high quality" setting, whose pass band ends at 0.913 and whose stop band
// begins at 1.0 of the lower Nyquist frequency. The models were trained on recordings
// resampled that way, and the beat tracker looks at frequencies right up to the band edge.
// `tools/export/measure_soxr.py` measures them; the filter coefficients then agree with
// soxr's to 2e-6.

/// Where the low-pass has let half of the amplitude go, as a share of the lower Nyquist
/// frequency.
const CUTOFF: f64 = 0.95687;
/// Width of the filter's transition band, as a share of the lower Nyquist frequency.
const TRANSITION: f64 = 0.0865;
/// How far below the pass band the stop band lies.
const ATTENUATION_DB: f64 = 128.9;
/// The most filter phases that are tabulated. Rate pairs that need more (uncommon rates such
/// as 44056 Hz) share phases between neighbouring output samples by interpolation.
const MAX_PHASES: usize = 2048;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-17 {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

/// Convert a mono signal from `from` Hz to `to` Hz. Returns the input unchanged when the
/// rates match.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    assert!(from > 0 && to > 0, "sample rates must be positive");
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let (from, to) = (u64::from(from), u64::from(to));
    let common = gcd(from, to);
    let (up, down) = ((to / common) as usize, (from / common) as usize);

    // All frequencies below are in cycles per input sample.
    let lower_nyquist = 0.5 * (to as f64 / from as f64).min(1.0);
    let cutoff = CUTOFF * lower_nyquist;
    let beta = 0.1102 * (ATTENUATION_DB - 8.7);
    let taps = ((ATTENUATION_DB - 7.95) / (2.285 * 2.0 * PI * TRANSITION * lower_nyquist)).ceil();
    let half = (taps / 2.0).ceil() as usize; // the filter reaches this many input samples each way
    let width = 2 * half + 2;

    // The low-pass at time `t` (in input samples) from its centre.
    let scale = 1.0 / bessel_i0(beta);
    let filter = |t: f64| -> f64 {
        let reach = t / (half as f64 + 1.0);
        if reach.abs() >= 1.0 {
            return 0.0;
        }
        let window = bessel_i0(beta * (1.0 - reach * reach).sqrt()) * scale;
        let x = 2.0 * cutoff * t;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        };
        2.0 * cutoff * sinc * window
    };

    // One set of coefficients per phase: the output sample lies `phase / phases` of an input
    // sample after input sample `i0`, and coefficient `k` applies to input `i0 - half + k`.
    let phases = up.min(MAX_PHASES);
    let mut table: Vec<f32> = Vec::with_capacity((phases + 1) * width);
    for phase in 0..=phases {
        let fraction = phase as f64 / phases as f64;
        table.extend((0..width).map(|k| filter(k as f64 - half as f64 - fraction) as f32));
    }

    let length = (input.len() as u64 * to).div_ceil(from) as usize;
    let mut output = vec![0.0f32; length];
    let exact = up <= MAX_PHASES;
    let mut blended = vec![0.0f32; width];
    for (m, out) in output.iter_mut().enumerate() {
        let position = m as u64 * down as u64; // in units of 1/up input samples
        let i0 = (position / up as u64) as isize;
        let phase = (position % up as u64) as usize;
        let coefficients: &[f32] = if exact {
            &table[phase * width..(phase + 1) * width]
        } else {
            let at = phase as f64 / up as f64 * phases as f64;
            let index = at.floor() as usize;
            let share = (at - index as f64) as f32;
            let (a, b) = (
                &table[index * width..][..width],
                &table[(index + 1) * width..][..width],
            );
            for ((c, &x), &y) in blended.iter_mut().zip(a).zip(b) {
                *c = x + (y - x) * share;
            }
            &blended
        };
        // Outside the recording there is silence.
        let first = i0 - half as isize;
        let lo = first.max(0) as usize;
        let hi = ((first + width as isize).max(0) as usize).min(input.len());
        if lo < hi {
            let skip = (lo as isize - first) as usize;
            *out = dot(&input[lo..hi], &coefficients[skip..skip + (hi - lo)]);
        }
    }
    output
}

/// Sum of products, in eight partial sums so that the compiler can use vector instructions.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 8];
    let (chunks_a, chunks_b) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = chunks_a
        .remainder()
        .iter()
        .zip(chunks_b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in chunks_a.zip(chunks_b) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f32>() + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(frequency: f64, rate: u32, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|n| (2.0 * PI * frequency * n as f64 / f64::from(rate)).sin() as f32)
            .collect()
    }

    /// Largest difference from a sine of the same frequency at the new rate, away from the
    /// ends where the recording borders on silence.
    fn error_against_sine(frequency: f64, from: u32, to: u32) -> f32 {
        let output = resample(&sine(frequency, from, from as usize), from, to);
        let expected = sine(frequency, to, output.len());
        let margin = to as usize / 10;
        output[margin..output.len() - margin]
            .iter()
            .zip(&expected[margin..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn tones_below_the_cutoff_pass_unchanged() {
        for (from, to) in [
            (44100, 22050),
            (48000, 44100),
            (22050, 44100),
            (96000, 44100),
        ] {
            for frequency in [100.0, 1000.0, 5000.0, 9000.0] {
                let error = error_against_sine(frequency, from, to);
                assert!(
                    error < 2e-5,
                    "{frequency} Hz, {from} to {to}: off by {error}"
                );
            }
        }
    }

    #[test]
    fn uncommon_rates_use_interpolated_phases() {
        // 44056 to 44100 Hz needs 11025 phases, more than are tabulated.
        let error = error_against_sine(1000.0, 44056, 44100);
        assert!(error < 1e-4, "off by {error}");
    }

    #[test]
    fn tones_above_the_new_nyquist_are_removed() {
        let output = resample(&sine(15000.0, 44100, 44100), 44100, 22050);
        let loudest = output[2000..20000]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(loudest < 2e-6, "a 15 kHz tone leaked through at {loudest}");
    }

    #[test]
    fn length_follows_the_ratio() {
        assert_eq!(resample(&[0.0; 44100], 44100, 22050).len(), 22050);
        assert_eq!(resample(&[0.0; 44101], 44100, 22050).len(), 22051);
        assert_eq!(resample(&[0.0; 48000], 48000, 44100).len(), 44100);
        assert_eq!(resample(&[0.0; 1000], 22050, 44100).len(), 2000);
        assert_eq!(resample(&[0.5; 7], 44100, 44100), vec![0.5; 7]);
        assert!(resample(&[], 48000, 44100).is_empty());
    }

    #[test]
    fn level_is_kept() {
        // A constant comes out as the same constant.
        let output = resample(&[0.25; 20000], 48000, 44100);
        assert!(output[2000..16000].iter().all(|v| (v - 0.25).abs() < 1e-5));
    }
}
