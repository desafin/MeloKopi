//! Cut a vocal recording into phrases at silences.
//!
//! The silence detection follows `slicer2.py` from openvpi/audio-slicer, as shipped in
//! openvpi/GAME (both MIT licensed, see THIRD_PARTY_NOTICES.md), so that the note model sees
//! audio cut the same way as in its reference implementation. MeloKopi adds an upper bound on
//! phrase length for stems that never fall fully silent.

use crate::pynum::{argmin, round_half_even};

/// A phrase cut out of a longer recording: `samples[start..start + len]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    /// Index of the first sample in the source recording.
    pub start: usize,
    /// Number of samples.
    pub len: usize,
    /// True when the phrase begins at a forced cut instead of a silence.
    pub forced: bool,
}

impl Chunk {
    /// Index one past the last sample.
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// Settings of the [`Slicer`]. Durations are in milliseconds. The defaults are the values GAME
/// uses for note extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlicerOptions {
    /// Level below which a frame counts as silent, in dB relative to full scale.
    pub threshold_db: f64,
    /// Shortest phrase a cut may leave behind.
    pub min_length: u32,
    /// Shortest silence that is cut at.
    pub min_interval: u32,
    /// Spacing of the level measurements.
    pub hop_size: u32,
    /// Most silence kept at either end of a phrase.
    pub max_sil_kept: u32,
    /// Longest phrase; longer ones are cut at their quietest point.
    pub max_length: u32,
}

impl Default for SlicerOptions {
    fn default() -> Self {
        Self {
            threshold_db: -40.0,
            min_length: 1000,
            min_interval: 200,
            hop_size: 20,
            max_sil_kept: 100,
            max_length: 30000,
        }
    }
}

/// The slicer cannot work with these settings.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SlicerError {
    #[error("min_length >= min_interval >= hop_size must hold")]
    LengthOrder,
    #[error("max_sil_kept >= hop_size must hold")]
    SilenceKept,
    #[error("max_length must be at least twice min_length")]
    MaxLength,
    #[error("the sample rate is too low for a hop of {hop_size} ms")]
    SampleRate { hop_size: u32 },
}

/// Silence-based slicer. All lengths below are in frames of `hop_size` samples, except
/// `hop_size` and `win_size`, which are in samples.
#[derive(Debug, Clone, PartialEq)]
pub struct Slicer {
    sample_rate: u32,
    threshold: f64,
    hop_size: usize,
    win_size: usize,
    min_length: usize,
    min_interval: usize,
    max_sil_kept: usize,
    max_length: usize,
}

impl Slicer {
    /// A slicer with GAME's settings.
    pub fn new(sample_rate: u32) -> Result<Self, SlicerError> {
        Self::with_options(sample_rate, SlicerOptions::default())
    }

    pub fn with_options(sample_rate: u32, options: SlicerOptions) -> Result<Self, SlicerError> {
        if !(options.min_length >= options.min_interval && options.min_interval >= options.hop_size)
        {
            return Err(SlicerError::LengthOrder);
        }
        if options.max_sil_kept < options.hop_size {
            return Err(SlicerError::SilenceKept);
        }
        if u64::from(options.max_length) < 2 * u64::from(options.min_length) {
            return Err(SlicerError::MaxLength);
        }
        let rate = f64::from(sample_rate);
        let samples = |milliseconds: u32| rate * f64::from(milliseconds) / 1000.0;
        let interval_samples = samples(options.min_interval);
        let hop_size = round_half_even(samples(options.hop_size));
        let win_size = round_half_even(interval_samples).min(4 * hop_size);
        if hop_size < 1 || win_size < 1 {
            return Err(SlicerError::SampleRate {
                hop_size: options.hop_size,
            });
        }
        let hop = hop_size as f64;
        Ok(Self {
            sample_rate,
            threshold: 10f64.powf(options.threshold_db / 20.0),
            hop_size: hop_size as usize,
            win_size: win_size as usize,
            min_length: round_half_even(samples(options.min_length) / hop) as usize,
            min_interval: round_half_even(interval_samples / hop) as usize,
            max_sil_kept: round_half_even(samples(options.max_sil_kept) / hop) as usize,
            max_length: round_half_even(samples(options.max_length) / hop) as usize,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Split a mono recording into phrases, in order.
    pub fn slice(&self, samples: &[f32]) -> Vec<Chunk> {
        let total_samples = samples.len();
        if total_samples == 0 {
            return Vec::new();
        }
        let rms = rms(samples, self.win_size, self.hop_size);
        let ranges = if total_samples.div_ceil(self.hop_size) <= self.min_length {
            vec![(0, rms.len())]
        } else {
            self.silence_ranges(&rms)
        };

        let mut chunks = Vec::new();
        for (begin, end) in ranges {
            for (sub_begin, sub_end, forced) in self.limit_length(&rms, begin, end) {
                let first = sub_begin * self.hop_size;
                let last = total_samples.min(sub_end * self.hop_size);
                if last > first {
                    chunks.push(Chunk {
                        start: first,
                        len: last - first,
                        forced,
                    });
                }
            }
        }
        chunks
    }

    /// Frame ranges of the phrases that remain after removing long silences.
    fn silence_ranges(&self, rms: &[f64]) -> Vec<(usize, usize)> {
        let total_frames = rms.len();
        // The quietest frame of `rms[from..=to]`, `to` being cut off at the end of the recording.
        let quietest = |from: usize, to: usize| {
            let to = (to + 1).min(total_frames);
            argmin(&rms[from..to]) + from
        };

        let mut sil_tags: Vec<(usize, usize)> = Vec::new();
        let mut silence_start: Option<usize> = None;
        let mut clip_start = 0;
        let keep = self.max_sil_kept;
        for (i, &level) in rms.iter().enumerate() {
            if level < self.threshold {
                silence_start.get_or_insert(i);
                continue;
            }
            let Some(start) = silence_start else {
                continue;
            };
            let is_leading_silence = start == 0 && i > keep;
            let need_slice_middle =
                i - start >= self.min_interval && i - clip_start >= self.min_length;
            if !is_leading_silence && !need_slice_middle {
                silence_start = None;
                continue;
            }
            if i - start <= keep {
                let pos = quietest(start, i);
                sil_tags.push(if start == 0 { (0, pos) } else { (pos, pos) });
                clip_start = pos;
            } else if i - start <= keep * 2 {
                let pos = quietest(i - keep, start + keep);
                let pos_l = quietest(start, start + keep);
                let pos_r = quietest(i - keep, i);
                if start == 0 {
                    sil_tags.push((0, pos_r));
                    clip_start = pos_r;
                } else {
                    sil_tags.push((pos_l.min(pos), pos_r.max(pos)));
                    clip_start = pos_r.max(pos);
                }
            } else {
                let pos_l = quietest(start, start + keep);
                let pos_r = quietest(i - keep, i);
                sil_tags.push(if start == 0 {
                    (0, pos_r)
                } else {
                    (pos_l, pos_r)
                });
                clip_start = pos_r;
            }
            silence_start = None;
        }

        if let Some(start) = silence_start
            && total_frames - start >= self.min_interval
        {
            let silence_end = total_frames.min(start + keep);
            sil_tags.push((quietest(start, silence_end), total_frames + 1));
        }

        let (Some(first), Some(last)) = (sil_tags.first(), sil_tags.last()) else {
            return vec![(0, total_frames)];
        };
        let mut ranges = Vec::new();
        if first.0 > 0 {
            ranges.push((0, first.0));
        }
        for pair in sil_tags.windows(2) {
            ranges.push((pair[0].1, pair[1].0));
        }
        if last.1 < total_frames {
            ranges.push((last.1, total_frames));
        }
        ranges.retain(|(begin, end)| end > begin);
        ranges
    }

    /// Cut a phrase longer than `max_length` at its quietest points.
    fn limit_length(&self, rms: &[f64], mut begin: usize, end: usize) -> Vec<(usize, usize, bool)> {
        let mut pieces = Vec::new();
        let mut forced = false;
        while end - begin > self.max_length {
            // Look for the quietest frame in the second half of the allowed length.
            let window_start = begin + self.max_length / 2;
            let window_end = (begin + self.max_length).min(end.saturating_sub(self.min_length));
            if window_end <= window_start {
                break;
            }
            let cut = argmin(&rms[window_start..window_end.min(rms.len())]) + window_start;
            pieces.push((begin, cut, forced));
            begin = cut;
            forced = true;
        }
        pieces.push((begin, end, forced));
        pieces
    }
}

/// Centered RMS envelope, one value per hop.
///
/// The reference pads the signal with half a frame of zeros on either side, takes the running
/// sum of the squares, and reads each frame's power as the difference of two running sums.
/// Only the running sums at frame starts and frame ends are kept here.
fn rms(samples: &[f32], frame_length: usize, hop_length: usize) -> Vec<f64> {
    let pad = frame_length / 2;
    let padded = samples.len() + 2 * pad;
    if padded < frame_length {
        return Vec::new();
    }
    let frames = (padded - frame_length + 1).div_ceil(hop_length);
    let mut at_start = vec![0.0f64; frames];
    let mut at_end = vec![0.0f64; frames];
    let (mut next_start, mut next_end) = (0, 0);
    let mut total = 0.0f64; // sum of the squares before `index`
    for index in 0..=padded {
        if next_start < frames && index == next_start * hop_length {
            at_start[next_start] = total;
            next_start += 1;
        }
        if next_end < frames && index == next_end * hop_length + frame_length {
            at_end[next_end] = total;
            next_end += 1;
        }
        if index >= pad && index < pad + samples.len() {
            let sample = f64::from(samples[index - pad]);
            total += sample * sample;
        }
    }
    at_start
        .iter()
        .zip(&at_end)
        .map(|(start, end)| ((end - start) / frame_length as f64).max(0.0).sqrt())
        .collect()
}
