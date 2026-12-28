//! The signal processing around the two exported networks.
//!
//! Only the networks themselves are ONNX graphs. What PyTorch did around them happens here:
//! the short-time Fourier transform in front of Demucs and its inverse behind it, cutting a
//! song into segments, the mel spectrogram in front of Beat This! and the peak picking
//! behind it.
//!
//! Every function follows its counterpart in `tools/export/reference.py`, which is checked
//! against the original Python packages. The tests in `tests/dsp.rs` compare the two.

use std::f64::consts::PI;
use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// Periodic Hann window, as `torch.hann_window`.
pub fn hann(size: usize) -> Vec<f64> {
    (0..size)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / size as f64).cos())
        .collect()
}

/// Index of the sample that stands in for position `i` of a signal of `len` samples when `i`
/// lies outside it: the signal is mirrored at its ends without repeating the end sample
/// (numpy's and PyTorch's "reflect" padding).
fn reflect(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let folded = i.rem_euclid(period);
    (if folded >= len as isize {
        period - folded
    } else {
        folded
    }) as usize
}

/// `signal` with `left` and `right` mirrored samples added.
fn pad_reflect(signal: &[f64], left: usize, right: usize) -> Vec<f64> {
    let len = signal.len();
    (0..left + len + right)
        .map(|i| signal[reflect(i as isize - left as isize, len)])
        .collect()
}

// --------------------------------------------------------------------------------------------
// Demucs
// --------------------------------------------------------------------------------------------

/// Sample rate Demucs works at.
pub const DEMUCS_RATE: u32 = 44100;
/// Samples per segment: the 7.8 seconds the model was trained on. The exported graph only
/// accepts this length.
pub const DEMUCS_SEGMENT: usize = 343_980;
const DEMUCS_NFFT: usize = 4096;
const DEMUCS_HOP: usize = 1024;
/// Frequency bins of the Demucs spectrogram: the highest bin of the transform is dropped.
pub const DEMUCS_BINS: usize = DEMUCS_NFFT / 2;

/// The spectrogram of Demucs and its inverse, as `HTDemucs._spec` and `HTDemucs._ispec`.
///
/// Frame `t` is centred on sample `t * 1024 + 512`, so a signal of `n` samples has
/// `ceil(n / 1024)` frames. Spectrograms are stored as two planes, real and imaginary, each
/// `bins * frames` values with the frames of one bin next to each other. That is the layout
/// of the model's input and output.
pub struct DemucsStft {
    window: Vec<f64>,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
}

impl Default for DemucsStft {
    fn default() -> Self {
        Self::new()
    }
}

impl DemucsStft {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f64>::new();
        Self {
            window: hann(DEMUCS_NFFT),
            forward: planner.plan_fft_forward(DEMUCS_NFFT),
            inverse: planner.plan_fft_inverse(DEMUCS_NFFT),
        }
    }

    /// Number of frames for a signal of `samples` samples.
    pub fn frames(samples: usize) -> usize {
        samples.div_ceil(DEMUCS_HOP)
    }

    /// Spectrogram of one channel. `re` and `im` must hold `DEMUCS_BINS * frames` values.
    pub fn spec(&self, wave: &[f32], re: &mut [f32], im: &mut [f32]) {
        let (nfft, hop) = (DEMUCS_NFFT, DEMUCS_HOP);
        let frames = Self::frames(wave.len());
        assert_eq!(re.len(), DEMUCS_BINS * frames);
        assert_eq!(im.len(), DEMUCS_BINS * frames);

        let signal: Vec<f64> = wave.iter().map(|&v| f64::from(v)).collect();
        let pad = hop / 2 * 3;
        let padded = pad_reflect(&signal, pad, pad + frames * hop - wave.len());
        // torch.stft(center=True) pads half a window on both sides, again by reflection.
        let padded = pad_reflect(&padded, nfft / 2, nfft / 2);

        let scale = 1.0 / (nfft as f64).sqrt();
        let mut block = self.forward.make_input_vec();
        let mut spectrum = self.forward.make_output_vec();
        for t in 0..frames {
            let start = (t + 2) * hop; // the first two frames lie in the padding and are not used
            for ((b, &s), &w) in block
                .iter_mut()
                .zip(&padded[start..start + nfft])
                .zip(&self.window)
            {
                *b = s * w;
            }
            self.forward
                .process(&mut block, &mut spectrum)
                .expect("buffer sizes match the plan");
            for (bin, value) in spectrum[..DEMUCS_BINS].iter().enumerate() {
                re[bin * frames + t] = (value.re * scale) as f32;
                im[bin * frames + t] = (value.im * scale) as f32;
            }
        }
    }

    /// Inverse of [`DemucsStft::spec`]: writes `out.len()` samples. The spectrogram must have
    /// `frames(out.len())` frames.
    pub fn ispec(&self, re: &[f32], im: &[f32], out: &mut [f32]) {
        let (nfft, hop) = (DEMUCS_NFFT, DEMUCS_HOP);
        let frames = Self::frames(out.len());
        assert_eq!(re.len(), DEMUCS_BINS * frames);
        assert_eq!(im.len(), DEMUCS_BINS * frames);

        // The two frames on each side that `spec` left out come back as silence. They still
        // count in the window sum below, as they do in torch.istft.
        let total = nfft + hop * (frames + 3);
        let mut signal = vec![0.0f64; total];
        let mut envelope = vec![0.0f64; total];
        for t in 0..frames + 4 {
            for (e, &w) in envelope[t * hop..t * hop + nfft]
                .iter_mut()
                .zip(&self.window)
            {
                *e += w * w;
            }
        }

        // realfft's inverse is unnormalised (it returns nfft times the signal), and the
        // forward transform divided by sqrt(nfft).
        let scale = (nfft as f64).sqrt() / nfft as f64;
        let mut spectrum = self.inverse.make_input_vec();
        let mut block = self.inverse.make_output_vec();
        for t in 0..frames {
            for (bin, value) in spectrum[..DEMUCS_BINS].iter_mut().enumerate() {
                *value = Complex::new(
                    f64::from(re[bin * frames + t]),
                    f64::from(im[bin * frames + t]),
                );
            }
            // A real signal has no imaginary part at frequency zero. numpy and PyTorch ignore
            // what the model put there; realfft insists on zero.
            spectrum[0].im = 0.0;
            spectrum[DEMUCS_BINS] = Complex::new(0.0, 0.0); // the dropped highest bin
            self.inverse
                .process(&mut spectrum, &mut block)
                .expect("buffer sizes match the plan");
            let start = (t + 2) * hop;
            for ((s, &b), &w) in signal[start..start + nfft]
                .iter_mut()
                .zip(&block)
                .zip(&self.window)
            {
                *s += b * scale * w;
            }
        }

        // Half a window of centring, then the padding `spec` added in front.
        let first = nfft / 2 + hop / 2 * 3;
        for (i, o) in out.iter_mut().enumerate() {
            *o = (signal[first + i] / envelope[first + i]) as f32;
        }
    }
}

/// One segment of a recording that is separated on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// First sample of the recording this segment covers.
    pub offset: usize,
    /// Number of samples it covers.
    pub chunk: usize,
    /// First sample of the window of [`DEMUCS_SEGMENT`] samples the model is given. May be
    /// negative, and the window may reach past the end: outside the recording is silence.
    pub start: isize,
    /// Where in the model's output the segment's result begins.
    pub skip: usize,
}

/// How a recording of `length` samples is cut into segments, as `demucs.apply.apply_model`
/// does it: segments overlap by a quarter, and a segment shorter than the model's length (the
/// last one, or a short song) is centred in the window, so that the model also hears what
/// lies beside it in the song.
pub fn demucs_plan(length: usize) -> Vec<Segment> {
    let segment = DEMUCS_SEGMENT;
    let stride = segment / 4 * 3; // int(0.75 * segment); the segment length is a multiple of 4
    (0..length)
        .step_by(stride)
        .map(|offset| {
            let chunk = segment.min(length - offset);
            let skip = (segment - chunk) / 2;
            Segment {
                offset,
                chunk,
                start: offset as isize - skip as isize,
                skip,
            }
        })
        .collect()
}

/// Cross-fade weight of sample `i` of a segment: a triangle that peaks in the middle.
pub fn demucs_weight(i: usize) -> f32 {
    let half = DEMUCS_SEGMENT / 2;
    let step = if i < half { i + 1 } else { DEMUCS_SEGMENT - i };
    step as f32 / half as f32
}

// --------------------------------------------------------------------------------------------
// Beat This!
// --------------------------------------------------------------------------------------------

/// Sample rate Beat This! works at.
pub const BEAT_RATE: u32 = 22050;
const BEAT_NFFT: usize = 1024;
const BEAT_HOP: usize = 441;
/// Mel bands per frame of the spectrogram.
pub const BEAT_MELS: usize = 128;
const BEAT_FMIN: f64 = 30.0;
const BEAT_FMAX: f64 = 11000.0;
/// The longest stretch of frames the model is given at once.
pub const BEAT_CHUNK: usize = 1500;
/// Frames at either end of a chunk whose predictions are not used: the model was not trained
/// on the edges of its input.
pub const BEAT_BORDER: usize = 6;
/// Frames per second of the spectrogram and of the model's predictions.
pub const BEAT_FPS: f64 = 50.0;

/// Slaney's mel scale: linear below 1 kHz, logarithmic above.
fn hz_to_mel(hz: f64) -> f64 {
    if hz >= 1000.0 {
        15.0 + (hz / 1000.0).ln() / (6.4f64.ln() / 27.0)
    } else {
        hz / (200.0 / 3.0)
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    if mel >= 15.0 {
        1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp()
    } else {
        mel * (200.0 / 3.0)
    }
}

/// Triangular mel filters as `torchaudio.functional.melscale_fbanks` builds them with
/// `mel_scale="slaney"` and no normalisation: `513 * 128` values, the bands of one frequency
/// bin next to each other.
pub fn mel_filterbank() -> Vec<f64> {
    let bins = BEAT_NFFT / 2 + 1;
    let nyquist = f64::from(BEAT_RATE / 2);
    let (low, high) = (hz_to_mel(BEAT_FMIN), hz_to_mel(BEAT_FMAX));
    let points: Vec<f64> = (0..BEAT_MELS + 2)
        .map(|i| mel_to_hz(low + (high - low) * i as f64 / (BEAT_MELS + 1) as f64))
        .collect();
    let mut filters = vec![0.0; bins * BEAT_MELS];
    for bin in 0..bins {
        let freq = nyquist * bin as f64 / (bins - 1) as f64;
        for mel in 0..BEAT_MELS {
            let down = (freq - points[mel]) / (points[mel + 1] - points[mel]);
            let up = (points[mel + 2] - freq) / (points[mel + 2] - points[mel + 1]);
            filters[bin * BEAT_MELS + mel] = down.min(up).max(0.0);
        }
    }
    filters
}

/// The log-mel spectrogram Beat This! listens to, as `beat_this.preprocessing.LogMelSpect`.
pub struct LogMel {
    window: Vec<f64>,
    forward: Arc<dyn RealToComplex<f64>>,
    /// Per mel band: the first frequency bin with a weight, and the weights from there on.
    bands: Vec<(usize, Vec<f64>)>,
}

impl Default for LogMel {
    fn default() -> Self {
        Self::new()
    }
}

impl LogMel {
    pub fn new() -> Self {
        let bins = BEAT_NFFT / 2 + 1;
        let filters = mel_filterbank();
        let bands = (0..BEAT_MELS)
            .map(|mel| {
                let column: Vec<f64> = (0..bins)
                    .map(|bin| filters[bin * BEAT_MELS + mel])
                    .collect();
                let first = column.iter().position(|&w| w > 0.0).unwrap_or(0);
                let last = column
                    .iter()
                    .rposition(|&w| w > 0.0)
                    .map_or(first, |i| i + 1);
                (first, column[first..last].to_vec())
            })
            .collect();
        Self {
            window: hann(BEAT_NFFT),
            forward: RealFftPlanner::<f64>::new().plan_fft_forward(BEAT_NFFT),
            bands,
        }
    }

    /// Number of frames for a signal of `samples` samples.
    pub fn frames(samples: usize) -> usize {
        1 + samples / BEAT_HOP
    }

    /// Spectrogram of a mono signal at [`BEAT_RATE`]: `frames * 128` values, the bands of one
    /// frame next to each other.
    pub fn compute(&self, signal: &[f32]) -> Vec<f32> {
        let nfft = BEAT_NFFT;
        let frames = Self::frames(signal.len());
        let signal: Vec<f64> = signal.iter().map(|&v| f64::from(v)).collect();
        let padded = pad_reflect(&signal, nfft / 2, nfft / 2);
        // normalized="frame_length": the transform is divided by the square root of its size.
        let scale = 1.0 / (nfft as f64).sqrt();

        let mut out = vec![0.0f32; frames * BEAT_MELS];
        let mut block = self.forward.make_input_vec();
        let mut spectrum = self.forward.make_output_vec();
        let mut magnitude = vec![0.0f64; nfft / 2 + 1];
        for t in 0..frames {
            let start = t * BEAT_HOP;
            for ((b, &s), &w) in block
                .iter_mut()
                .zip(&padded[start..start + nfft])
                .zip(&self.window)
            {
                *b = s * w;
            }
            self.forward
                .process(&mut block, &mut spectrum)
                .expect("buffer sizes match the plan");
            for (m, value) in magnitude.iter_mut().zip(&spectrum) {
                *m = value.norm() * scale;
            }
            for (mel, (first, weights)) in self.bands.iter().enumerate() {
                let energy: f64 = weights
                    .iter()
                    .zip(&magnitude[*first..])
                    .map(|(w, m)| w * m)
                    .sum();
                out[t * BEAT_MELS + mel] = (1000.0 * energy).ln_1p() as f32;
            }
        }
        out
    }
}

/// One chunk of a spectrogram that the beat model is given at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeatChunk {
    /// The frame the chunk's first position stands for. Negative for the first chunk.
    pub start: isize,
    /// The chunk holds the frames `lo..hi` of the spectrogram,
    pub lo: usize,
    pub hi: usize,
    /// with this many frames of zeros in front
    pub left: usize,
    /// and behind.
    pub right: usize,
}

/// How a spectrogram of `total` frames is cut into chunks, as
/// `beat_this.inference.split_piece` does it: chunks overlap by twice [`BEAT_BORDER`], and
/// the last one is moved back so that it ends with the song instead of being short.
pub fn beat_plan(total: usize) -> Vec<BeatChunk> {
    let (chunk, border) = (BEAT_CHUNK as isize, BEAT_BORDER as isize);
    let total = total as isize;
    let mut starts: Vec<isize> = (-border..total - border)
        .step_by((chunk - 2 * border) as usize)
        .collect();
    if total > chunk - 2 * border
        && let Some(last) = starts.last_mut()
    {
        *last = total - (chunk - border);
    }
    starts
        .into_iter()
        .map(|start| BeatChunk {
            start,
            lo: start.max(0) as usize,
            hi: (start + chunk).min(total) as usize,
            left: (-start).max(0) as usize,
            right: border.min(start + chunk - total).max(0) as usize,
        })
        .collect()
}

/// Frames that are the largest within three frames to either side and above zero (a
/// probability over one half). Of a run of adjacent peaks, the mean position is kept.
fn peaks(logits: &[f32]) -> Vec<f64> {
    let mut found: Vec<f64> = Vec::new();
    let mut run = 0usize; // peaks merged into the last entry of `found`
    for (i, &value) in logits.iter().enumerate() {
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(logits.len());
        if value <= 0.0 || logits[lo..hi].iter().any(|&other| other > value) {
            continue;
        }
        match found.last_mut() {
            // As beat_this' deduplicate_peaks: a peak within one frame of the running mean
            // joins it.
            Some(position) if i as f64 - *position <= 1.0 => {
                run += 1;
                *position += (i as f64 - *position) / run as f64;
            }
            _ => {
                found.push(i as f64);
                run = 1;
            }
        }
    }
    found
}

/// Beat and downbeat times in seconds from the model's logits per frame, as the "minimal"
/// post-processing of Beat This!.
pub fn pick_beats(beat: &[f32], downbeat: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let beats: Vec<f64> = peaks(beat)
        .into_iter()
        .map(|frame| frame / BEAT_FPS)
        .collect();
    let mut downbeats: Vec<f64> = peaks(downbeat).into_iter().map(|f| f / BEAT_FPS).collect();
    if !beats.is_empty() {
        // A downbeat is a beat: move each one onto the nearest beat.
        for time in &mut downbeats {
            let mut nearest = beats[0];
            for &candidate in &beats[1..] {
                if (candidate - *time).abs() < (nearest - *time).abs() {
                    nearest = candidate;
                }
            }
            *time = nearest;
        }
    }
    downbeats.sort_by(f64::total_cmp);
    downbeats.dedup();
    (beats, downbeats)
}
