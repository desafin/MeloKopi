//! Reading and writing audio.
//!
//! MP3, AAC/M4A, FLAC, Ogg Vorbis, WAV, AIFF and a few more are decoded by MeloKopi itself.
//! Anything else (Opus, video files, ...) is handed to `ffmpeg` when it is installed.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::resample::resample;

/// Sample rate of every recording MeloKopi works on and writes.
pub const SAMPLE_RATE: u32 = 44100;

/// The input could not be read as audio, or the output could not be written.
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("Input file not found: {0}")]
    NotFound(PathBuf),
    #[error("{name} could not be read as audio: {reason}. {hint}")]
    Unreadable {
        name: String,
        reason: String,
        hint: Remedy,
    },
    #[error("{0} contains no audio")]
    Empty(String),
    #[error("ffmpeg could not decode {name}: {detail}")]
    Ffmpeg { name: String, detail: String },
    #[error("Could not write {path}: {reason}")]
    Write { path: PathBuf, reason: String },
}

/// What helps when a file cannot be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remedy {
    /// ffmpeg reads more formats than MeloKopi does by itself.
    Ffmpeg,
    /// The file has more than two channels: ffmpeg folds them down, or the user does.
    FfmpegOrStereo,
}

impl std::fmt::Display for Remedy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Remedy::Ffmpeg => "Install ffmpeg to read more formats",
            Remedy::FfmpegOrStereo => "Install ffmpeg to read it, or convert it to stereo first",
        })
    }
}

/// A stereo recording at [`SAMPLE_RATE`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Audio {
    /// Left and right channel, of equal length.
    pub channels: [Vec<f32>; 2],
}

impl Audio {
    pub fn new(left: Vec<f32>, right: Vec<f32>) -> Self {
        assert_eq!(
            left.len(),
            right.len(),
            "both channels must have the same length"
        );
        Self {
            channels: [left, right],
        }
    }

    /// Number of samples per channel.
    pub fn len(&self) -> usize {
        self.channels[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn duration_seconds(&self) -> f64 {
        self.len() as f64 / f64::from(SAMPLE_RATE)
    }

    /// The average of the two channels.
    pub fn to_mono(&self) -> Vec<f32> {
        self.channels[0]
            .iter()
            .zip(&self.channels[1])
            .map(|(l, r)| (l + r) * 0.5)
            .collect()
    }
}

/// Decode a file into stereo at [`SAMPLE_RATE`]. Mono input is copied to both channels.
pub fn decode(path: &Path) -> Result<Audio, AudioError> {
    if !path.is_file() {
        return Err(AudioError::NotFound(path.to_path_buf()));
    }
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let audio = match decode_builtin(path) {
        Ok(Some(audio)) => audio,
        // More than two channels: ffmpeg knows how to fold surround sound down to stereo.
        Ok(None) => match decode_with_ffmpeg(path, &name) {
            Some(result) => result?,
            None => {
                return Err(AudioError::Unreadable {
                    name,
                    reason: "it has more than two channels".into(),
                    hint: Remedy::FfmpegOrStereo,
                });
            }
        },
        Err(reason) => match decode_with_ffmpeg(path, &name) {
            Some(result) => result?,
            None => {
                return Err(AudioError::Unreadable {
                    name,
                    reason,
                    hint: Remedy::Ffmpeg,
                });
            }
        },
    };
    if audio.is_empty() {
        return Err(AudioError::Empty(name));
    }
    Ok(audio)
}

/// Decode with the built-in decoders. `Ok(None)` means the file is fine but has more than two
/// channels; `Err` carries the reason it could not be read.
fn decode_builtin(path: &Path) -> Result<Option<Audio>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    // Which part of an MP4 track is the music. The decoder below does not look at this.
    let edit = crate::mp4::edit(&mut file);
    std::io::Seek::rewind(&mut file).map_err(|e| e.to_string())?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| e.to_string())?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or("it has no audio track")?;
    let parameters = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or("its audio track has no codec parameters")?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(parameters, &AudioDecoderOptions::default())
        .map_err(|e| e.to_string())?;
    let track_id = track.id;

    let mut rate = 0u32;
    let mut count = 0usize;
    let mut interleaved: Vec<f32> = Vec::new();
    let mut packet_samples: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // A damaged or cut-off file: keep what was decoded so far.
            Err(SymphoniaError::IoError(_) | SymphoniaError::DecodeError(_)) => break,
            Err(error) => return Err(error.to_string()),
        };
        if packet.track_id != track_id {
            continue;
        }
        let buffer = match decoder.decode(&packet) {
            Ok(buffer) => buffer,
            Err(SymphoniaError::IoError(_) | SymphoniaError::DecodeError(_)) => continue,
            Err(error) => return Err(error.to_string()),
        };
        let spec = buffer.spec();
        if count == 0 {
            (rate, count) = (spec.rate(), spec.channels().count());
        } else if (rate, count) != (spec.rate(), spec.channels().count()) {
            return Err("its sample rate or channel count changes midway".into());
        }
        buffer.copy_to_vec_interleaved(&mut packet_samples);
        interleaved.extend_from_slice(&packet_samples);
    }
    if let Some(edit) = edit {
        edit.apply(&mut interleaved, count, rate);
    }
    match count {
        0 => Err("no audio could be decoded".into()),
        1 => {
            let mono = resample(&interleaved, rate, SAMPLE_RATE);
            Ok(Some(Audio::new(mono.clone(), mono)))
        }
        2 => {
            let left: Vec<f32> = interleaved.iter().step_by(2).copied().collect();
            let right: Vec<f32> = interleaved.iter().skip(1).step_by(2).copied().collect();
            drop(interleaved);
            Ok(Some(Audio::new(
                resample(&left, rate, SAMPLE_RATE),
                resample(&right, rate, SAMPLE_RATE),
            )))
        }
        _ => Ok(None),
    }
}

/// Decode by running `ffmpeg`. `None` when ffmpeg is not installed.
fn decode_with_ffmpeg(path: &Path, name: &str) -> Option<Result<Audio, AudioError>> {
    // An absolute path can never be mistaken for an ffmpeg option.
    let absolute = std::path::absolute(path).ok()?;
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&absolute)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
        ])
        .arg(SAMPLE_RATE.to_string())
        .arg("-")
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr
            .trim()
            .lines()
            .last()
            .unwrap_or("unknown error")
            .trim()
            .to_string();
        return Some(Err(AudioError::Ffmpeg {
            name: name.to_string(),
            detail,
        }));
    }
    let samples: Vec<f32> = output
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let left = samples.iter().step_by(2).copied().collect();
    let right = samples
        .iter()
        .skip(1)
        .step_by(2)
        .copied()
        .collect::<Vec<f32>>();
    let mut audio = Audio {
        channels: [left, right],
    };
    let frames = audio.channels[1].len();
    audio.channels[0].truncate(frames);
    Some(Ok(audio))
}

/// Bring a recording up or down to a level the note model was made for.
///
/// The note model, and the silence detection in front of it, work with absolute levels: the
/// same voice 24 dB quieter loses most of its notes. The loudest moments (99.9th percentile)
/// are scaled to `target`, without letting any sample exceed full scale. Silence stays
/// silence.
pub fn normalize_level(mono: &mut [f32], target: f32) {
    if mono.is_empty() {
        return;
    }
    let mut magnitude: Vec<f32> = mono.iter().map(|v| v.abs()).collect();
    // The 99.9th percentile with linear interpolation between the two nearest values, as
    // numpy.percentile computes it.
    let position = 0.999 * (magnitude.len() - 1) as f64;
    let index = position.floor() as usize;
    let (_, &mut below, above) = magnitude.select_nth_unstable_by(index, f32::total_cmp);
    let next = above.iter().copied().fold(f32::INFINITY, f32::min);
    let peak = above.iter().copied().fold(below, f32::max);
    let loud = if next.is_finite() {
        below + (next - below) * (position - index as f64) as f32
    } else {
        below
    };
    if loud < 1e-4 {
        return;
    }
    let gain = (f64::from(target) / f64::from(loud)).min(1.0 / f64::from(peak)) as f32;
    for value in mono {
        *value *= gain;
    }
}

/// Write channels of equal length as a 16-bit PCM WAV file at [`SAMPLE_RATE`].
pub fn write_wav(path: &Path, channels: &[&[f32]]) -> Result<(), AudioError> {
    let failed = |reason: String| AudioError::Write {
        path: path.to_path_buf(),
        reason,
    };
    let spec = hound::WavSpec {
        channels: channels.len() as u16,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(|e| failed(e.to_string()))?;
    let frames = channels.first().map_or(0, |c| c.len());
    for frame in 0..frames {
        for channel in channels {
            // Full scale is 32768 steps; what would overflow is clipped.
            let value = (channel[frame] * 32768.0)
                .round_ties_even()
                .clamp(-32768.0, 32767.0);
            writer
                .write_sample(value as i16)
                .map_err(|e| failed(e.to_string()))?;
        }
    }
    writer.finalize().map_err(|e| failed(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_recordings_are_brought_up_to_the_target() {
        // Half a second of a tone at 0.05, then silence.
        let mut mono: Vec<f32> = (0..2000)
            .map(|n| {
                if n < 1000 {
                    0.05 * (n as f32 * 0.3).sin()
                } else {
                    0.0
                }
            })
            .collect();
        normalize_level(&mut mono, 0.8);
        let peak = mono.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.79 && peak <= 1.0, "peak {peak}");
        assert!(mono[1000..].iter().all(|&v| v == 0.0)); // silence stays silence
    }

    #[test]
    fn no_sample_exceeds_full_scale() {
        // One click far above the rest: the click, not the percentile, limits the gain.
        let mut mono = vec![0.01f32; 100_000];
        mono[5] = 0.5;
        normalize_level(&mut mono, 0.8);
        assert!((mono[5] - 1.0).abs() < 1e-6);
        assert!((mono[0] - 0.02).abs() < 1e-6);
    }

    #[test]
    fn silence_is_left_alone() {
        let mut mono = vec![1e-6f32; 1000];
        normalize_level(&mut mono, 0.8);
        assert!(mono.iter().all(|&v| v == 1e-6));
        normalize_level(&mut [], 0.8);
    }

    #[test]
    fn wav_files_round_trip() {
        let dir = std::env::temp_dir().join(format!("melokopi-audio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tone.wav");
        let left: Vec<f32> = (0..4410).map(|n| 0.5 * (n as f32 * 0.05).sin()).collect();
        let right: Vec<f32> = left.iter().map(|v| -v).collect();
        write_wav(&path, &[&left, &right]).unwrap();

        let audio = decode(&path).unwrap();
        assert_eq!(audio.len(), 4410);
        for (a, b) in audio.channels[0].iter().zip(&left) {
            assert!((a - b).abs() < 1.0 / 32768.0);
        }
        assert!(
            audio.channels[1]
                .iter()
                .zip(&right)
                .all(|(a, b)| (a - b).abs() < 1.0 / 32768.0)
        );

        // Mono files come back on both channels at the same level.
        write_wav(&path, &[&left]).unwrap();
        let mono = decode(&path).unwrap();
        assert_eq!(mono.channels[0], mono.channels[1]);
        assert!((mono.channels[0][100] - left[100]).abs() < 1.0 / 32768.0);

        // Out-of-range samples are clipped, not wrapped around.
        write_wav(&path, &[&[2.0, -2.0, 1.0]]).unwrap();
        let clipped = decode(&path).unwrap();
        assert!(clipped.channels[0][0] > 0.999 && clipped.channels[0][1] < -0.999);
        assert!(clipped.channels[0][2] > 0.999);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_and_unreadable_files_are_reported() {
        let missing = decode(Path::new("/nonexistent/song.mp3")).unwrap_err();
        assert!(matches!(missing, AudioError::NotFound(_)));

        let dir = std::env::temp_dir().join(format!("melokopi-audio-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("notes.txt");
        std::fs::write(&path, "this is not audio").unwrap();
        let error = decode(&path).unwrap_err();
        assert!(
            matches!(
                error,
                AudioError::Unreadable { .. } | AudioError::Ffmpeg { .. }
            ),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
