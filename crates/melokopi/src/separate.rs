//! Splitting a song into vocals and accompaniment with Demucs.
//!
//! The network is the `htdemucs` model of Demucs, exported to ONNX by
//! `tools/export/export_demucs.py`. What surrounds it follows `demucs_separate` in
//! `tools/export/reference.py`: the song is cut into segments of 7.8 seconds that overlap by
//! a quarter, each is separated on its own, and where two overlap their results are
//! cross-faded.
//!
//! Demucs' own default additionally shifts the song by a random amount of up to half a second
//! before cutting it, so that the segment borders fall somewhere else on every run. MeloKopi
//! leaves that out: the same song gives the same stems every time.

use std::path::Path;

use ort::session::Session;
use ort::value::TensorRef;

use crate::audio::Audio;
use crate::dsp::{DEMUCS_BINS, DEMUCS_SEGMENT, DemucsStft, demucs_plan, demucs_weight};
use crate::progress::Progress;
use crate::runtime::{ModelError, Runtime, run_error};

/// How many of the model's four sources each exported stem holds: the vocals, and the sum of
/// drums, bass and everything else.
const STEM_SOURCES: [f64; 2] = [1.0, 3.0];

/// A song split in two.
#[derive(Debug, Clone, PartialEq)]
pub struct Stems {
    pub vocals: Audio,
    pub accompaniment: Audio,
}

/// The Demucs separation model.
pub struct Separator {
    session: Session,
}

impl Separator {
    pub fn load(runtime: &Runtime, model: &Path) -> Result<Self, ModelError> {
        Ok(Self {
            session: runtime.load(model)?,
        })
    }

    /// Split a song into vocals and accompaniment of the same length.
    pub fn separate(&mut self, song: &Audio, progress: Progress) -> Result<Stems, ModelError> {
        let session = &mut self.session;
        let frames = DemucsStft::frames(DEMUCS_SEGMENT);
        let mut run = |mix: &[f32], mag: &[f32]| -> Result<(Vec<f32>, Vec<f32>), ModelError> {
            let failed = run_error("Demucs");
            let mix = TensorRef::from_array_view(([1, 2, DEMUCS_SEGMENT], mix)).map_err(&failed)?;
            let mag =
                TensorRef::from_array_view(([1, 4, DEMUCS_BINS, frames], mag)).map_err(&failed)?;
            let outputs = session
                .run(ort::inputs!["mix" => mix, "mag" => mag])
                .map_err(&failed)?;
            let (_, spec) = outputs["spec"]
                .try_extract_tensor::<f32>()
                .map_err(&failed)?;
            let (_, wave) = outputs["wave"]
                .try_extract_tensor::<f32>()
                .map_err(&failed)?;
            Ok((spec.to_vec(), wave.to_vec()))
        };
        separate_with(&mut run, song, progress)
    }
}

/// The network: takes a segment (`2 * DEMUCS_SEGMENT` samples, one channel after the other)
/// and its spectrogram, and returns the spectrogram and the waveform part of both stems.
type Network<'a> = &'a mut dyn FnMut(&[f32], &[f32]) -> Result<(Vec<f32>, Vec<f32>), ModelError>;

/// [`Separator::separate`] with the network as a parameter.
pub(crate) fn separate_with(
    run: Network,
    song: &Audio,
    progress: Progress,
) -> Result<Stems, ModelError> {
    let length = song.len();
    let segment = DEMUCS_SEGMENT;
    let stft = DemucsStft::new();
    let frames = DemucsStft::frames(segment);
    let plane = DEMUCS_BINS * frames;

    // Demucs expects a song at a standard level: the mean and the spread of its mono mix are
    // taken out here and put back at the end.
    let (mean, std) = level(song);
    let mix: Vec<Vec<f32>> = song
        .channels
        .iter()
        .map(|c| {
            c.iter()
                .map(|&v| ((f64::from(v) - mean) / std) as f32)
                .collect()
        })
        .collect();

    let mut out = vec![vec![vec![0.0f32; length]; 2]; 2]; // [stem][channel][sample]
    let mut weights = vec![0.0f32; length];
    let mut window = vec![0.0f32; 2 * segment];
    let mut mag = vec![0.0f32; 4 * plane];
    let mut time = vec![0.0f32; segment];
    let plan = demucs_plan(length);
    for (number, part) in plan.iter().enumerate() {
        // The window the model hears. Outside the song there is silence.
        let lo = part.start.max(0) as usize;
        let hi = ((part.start + segment as isize) as usize).min(length);
        let at = (lo as isize - part.start) as usize;
        window.fill(0.0);
        for (channel, samples) in mix.iter().enumerate() {
            window[channel * segment + at..][..hi - lo].copy_from_slice(&samples[lo..hi]);
        }
        for (wave, planes) in window.chunks(segment).zip(mag.chunks_mut(2 * plane)) {
            let (re, im) = planes.split_at_mut(plane);
            stft.spec(wave, re, im);
        }

        let (spec, wave) = run(&window, &mag)?;
        if spec.len() != 2 * 4 * plane || wave.len() != 2 * 2 * segment {
            return Err(ModelError::Run {
                what: "Demucs",
                reason: "the model returned data of an unexpected size".into(),
            });
        }

        // A stem is the inverse transform of its spectrogram plus its waveform part.
        for (stem, channels) in out.iter_mut().enumerate() {
            for (channel, target) in channels.iter_mut().enumerate() {
                let planes = &spec[(stem * 4 + channel * 2) * plane..][..2 * plane];
                stft.ispec(&planes[..plane], &planes[plane..], &mut time);
                let direct = &wave[(stem * 2 + channel) * segment..][..segment];
                let target = &mut target[part.offset..part.offset + part.chunk];
                for (i, t) in target.iter_mut().enumerate() {
                    *t += demucs_weight(i) * (time[part.skip + i] + direct[part.skip + i]);
                }
            }
        }
        for (i, w) in weights[part.offset..part.offset + part.chunk]
            .iter_mut()
            .enumerate()
        {
            *w += demucs_weight(i);
        }
        progress((number + 1) as f32 / plan.len() as f32)?;
    }

    // Demucs adds the song's mean level back to each of its four sources. The accompaniment
    // is the sum of three of them, so it gets the mean three times.
    let mut stems = out
        .into_iter()
        .zip(STEM_SOURCES)
        .map(|(channels, sources)| {
            let offset = (mean * sources) as f32;
            let mut channels = channels.into_iter().map(|mut samples| {
                for (v, &w) in samples.iter_mut().zip(&weights) {
                    *v = *v / w * std as f32 + offset;
                }
                samples
            });
            Audio::new(
                channels.next().unwrap_or_default(),
                channels.next().unwrap_or_default(),
            )
        });
    let vocals = stems.next().unwrap_or_default();
    let accompaniment = stems.next().unwrap_or_default();
    Ok(Stems {
        vocals,
        accompaniment,
    })
}

/// Mean and standard deviation of the song's mono mix.
fn level(song: &Audio) -> (f64, f64) {
    let count = song.len();
    if count == 0 {
        return (0.0, 1.0);
    }
    let mono = || {
        song.channels[0]
            .iter()
            .zip(&song.channels[1])
            .map(|(l, r)| (f64::from(*l) + f64::from(*r)) / 2.0)
    };
    let mean = mono().sum::<f64>() / count as f64;
    let squares: f64 = mono().map(|v| (v - mean) * (v - mean)).sum();
    let std = if count > 1 {
        (squares / (count - 1) as f64).sqrt()
    } else {
        0.0
    };
    (mean, std + 1e-8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for the network whose "vocals" are the input and whose "accompaniment" is
    /// twice the input, both in the waveform part. The spectrogram part is silent.
    fn echo(mix: &[f32], mag: &[f32]) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let spec = vec![0.0; 2 * mag.len()];
        let mut wave = mix.to_vec();
        wave.extend(mix.iter().map(|v| 2.0 * v));
        Ok((spec, wave))
    }

    fn song(length: usize) -> Audio {
        let left: Vec<f32> = (0..length)
            .map(|n| 0.3 * (n as f32 * 0.01).sin() + 0.05)
            .collect();
        let right: Vec<f32> = (0..length)
            .map(|n| 0.2 * (n as f32 * 0.023).cos() + 0.05)
            .collect();
        Audio::new(left, right)
    }

    #[test]
    fn segments_are_put_back_together_seamlessly() {
        // Shorter than a segment, exactly one, and several with a short last one.
        for length in [5_000, DEMUCS_SEGMENT, 2 * DEMUCS_SEGMENT + 12_345] {
            let input = song(length);
            let mut steps = Vec::new();
            let stems = separate_with(&mut echo, &input, &mut |done| {
                steps.push(done);
                Ok(())
            })
            .unwrap();
            assert_eq!(stems.vocals.len(), length);
            assert_eq!(stems.accompaniment.len(), length);
            let (mean, _) = level(&input);
            for channel in 0..2 {
                let original = &input.channels[channel];
                let worst = |stem: &Audio, expect: &dyn Fn(f32) -> f32| {
                    stem.channels[channel]
                        .iter()
                        .zip(original)
                        .map(|(got, &x)| (got - expect(x)).abs())
                        .fold(0.0f32, f32::max)
                };
                assert!(worst(&stems.vocals, &|x| x) < 1e-5);
                // Twice the song around its mean, plus the mean once for each of three sources.
                let mean = mean as f32;
                assert!(worst(&stems.accompaniment, &|x| 2.0 * (x - mean) + 3.0 * mean) < 1e-5);
            }
            assert_eq!(steps.last(), Some(&1.0));
            assert!(steps.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    fn cancelling_stops_the_separation() {
        let input = song(3 * DEMUCS_SEGMENT);
        let mut calls = 0;
        let result = separate_with(
            &mut |mix, mag| {
                calls += 1;
                echo(mix, mag)
            },
            &input,
            &mut |_| Err(crate::progress::Cancelled),
        );
        assert!(matches!(result, Err(ModelError::Cancelled)));
        assert_eq!(calls, 1);
    }
}
