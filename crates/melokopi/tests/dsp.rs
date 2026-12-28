//! The signal processing against `tools/export/reference.py`.
//!
//! `tests/fixtures/dsp.json` is written by `tools/export/make_dsp_fixtures.py`.

use std::f64::consts::PI;

use melokopi::dsp::{
    BEAT_MELS, BeatChunk, DEMUCS_BINS, DemucsStft, LogMel, Segment, beat_plan, demucs_plan,
    demucs_weight, mel_filterbank, pick_beats,
};
use serde_json::Value;

fn fixtures() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dsp.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture file")).expect("JSON")
}

/// Two sine tones and noise from a linear congruential generator. The same signal as
/// `test_signal` in `make_dsp_fixtures.py`; keep the two in step.
fn test_signal(length: usize, rate: u32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..length)
        .map(|n| {
            state = (state * 1_103_515_245 + 12345) % 2_147_483_648;
            let noise = state as f64 / 2_147_483_648.0 * 2.0 - 1.0;
            let t = n as f64 / f64::from(rate);
            (0.4 * (2.0 * PI * 220.0 * t).sin()
                + 0.2 * (2.0 * PI * 3520.5 * t + 0.5).sin()
                + 0.05 * noise) as f32
        })
        .collect()
}

fn usize_of(value: &Value) -> usize {
    value.as_u64().expect("non-negative integer") as usize
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_f64().expect("number"))
        .collect()
}

fn assert_close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!(
        (got - want).abs() <= tolerance,
        "{what}: got {got}, want {want}"
    );
}

#[test]
fn demucs_spectrogram_and_its_inverse_match_the_reference() {
    let stft = DemucsStft::new();
    for case in fixtures()["demucs_spec"].as_array().unwrap() {
        let length = usize_of(&case["length"]);
        let seed = case["seed"].as_u64().unwrap();
        let frames = usize_of(&case["frames"]);
        assert_eq!(DemucsStft::frames(length), frames);

        let waves = [
            test_signal(length, 44100, seed),
            test_signal(length, 44100, seed + 1),
        ];
        let plane = DEMUCS_BINS * frames;
        // Laid out as the model takes it: real and imaginary plane of each channel in turn.
        let mut mag = vec![0.0f32; 4 * plane];
        for (wave, planes) in waves.iter().zip(mag.chunks_mut(2 * plane)) {
            let (re, im) = planes.split_at_mut(plane);
            stft.spec(wave, re, im);
        }
        for entry in case["mag"].as_array().unwrap() {
            let (c, bin, frame) = (
                usize_of(&entry[0]),
                usize_of(&entry[1]),
                usize_of(&entry[2]),
            );
            let got = mag[c * plane + bin * frames + frame];
            assert_close(
                f64::from(got),
                entry[3].as_f64().unwrap(),
                2e-5,
                "spectrogram value",
            );
        }
        let sum: f64 = mag.iter().map(|&v| f64::from(v.abs())).sum();
        let want = case["mag_abs_sum"].as_f64().unwrap();
        assert_close(sum / want, 1.0, 1e-5, "sum of magnitudes");

        let mut back = [vec![0.0f32; length], vec![0.0f32; length]];
        for (out, planes) in back.iter_mut().zip(mag.chunks(2 * plane)) {
            let (re, im) = planes.split_at(plane);
            stft.ispec(re, im, out);
        }
        for entry in case["inverse"].as_array().unwrap() {
            let got = back[usize_of(&entry[0])][usize_of(&entry[1])];
            assert_close(
                f64::from(got),
                entry[2].as_f64().unwrap(),
                2e-5,
                "inverse value",
            );
        }
    }
}

#[test]
fn the_inverse_gives_the_signal_back_away_from_the_ends() {
    // Near the ends two of the four overlapping frames are missing by design, so only the
    // middle of the signal comes back unchanged.
    let wave = test_signal(20_000, 44100, 11);
    let frames = DemucsStft::frames(wave.len());
    let (mut re, mut im) = (
        vec![0.0; DEMUCS_BINS * frames],
        vec![0.0; DEMUCS_BINS * frames],
    );
    let stft = DemucsStft::new();
    stft.spec(&wave, &mut re, &mut im);
    let mut back = vec![0.0f32; wave.len()];
    stft.ispec(&re, &im, &mut back);
    // What remains is the highest frequency bin, which Demucs drops.
    let worst = wave[4096..15_000]
        .iter()
        .zip(&back[4096..15_000])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 2e-3, "largest difference {worst}");
}

#[test]
fn mel_filters_match_torchaudio() {
    let fixture = &fixtures()["mel_filterbank"];
    let filters = mel_filterbank();
    let shape = fixture["shape"].as_array().unwrap();
    assert_eq!((usize_of(&shape[0]), usize_of(&shape[1])), (513, BEAT_MELS));
    assert_eq!(filters.len(), 513 * BEAT_MELS);
    for entry in fixture["values"].as_array().unwrap() {
        let got = filters[usize_of(&entry[0]) * BEAT_MELS + usize_of(&entry[1])];
        assert_close(got, entry[2].as_f64().unwrap(), 1e-9, "filter weight");
    }
    for (mel, want) in floats(&fixture["column_sums"]).into_iter().enumerate() {
        let got: f64 = (0..513).map(|bin| filters[bin * BEAT_MELS + mel]).sum();
        assert_close(got, want, 1e-9, "band sum");
    }
    let nonzero = filters.iter().filter(|&&w| w != 0.0).count();
    assert_eq!(nonzero, usize_of(&fixture["nonzero"]));
}

#[test]
fn log_mel_spectrogram_matches_the_reference() {
    let log_mel = LogMel::new();
    for case in fixtures()["log_mel"].as_array().unwrap() {
        let length = usize_of(&case["length"]);
        let signal = test_signal(length, 22050, case["seed"].as_u64().unwrap());
        let spect = log_mel.compute(&signal);
        let frames = usize_of(&case["frames"]);
        assert_eq!(LogMel::frames(length), frames);
        assert_eq!(spect.len(), frames * BEAT_MELS);
        for entry in case["values"].as_array().unwrap() {
            let got = spect[usize_of(&entry[0]) * BEAT_MELS + usize_of(&entry[1])];
            assert_close(
                f64::from(got),
                entry[2].as_f64().unwrap(),
                2e-5,
                "log-mel value",
            );
        }
        for (frame, want) in floats(&case["frame_sums"]).into_iter().enumerate() {
            let got: f64 = spect[frame * BEAT_MELS..][..BEAT_MELS]
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            assert_close(got, want, 2e-3, "frame sum");
        }
    }
}

#[test]
fn spectrograms_are_cut_into_the_same_chunks() {
    for case in fixtures()["beat_plan"].as_array().unwrap() {
        let want: Vec<BeatChunk> = case["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| BeatChunk {
                start: c[0].as_i64().unwrap() as isize,
                lo: usize_of(&c[1]),
                hi: usize_of(&c[2]),
                left: usize_of(&c[3]),
                right: usize_of(&c[4]),
            })
            .collect();
        assert_eq!(
            beat_plan(usize_of(&case["total"])),
            want,
            "total {}",
            case["total"]
        );
    }
}

#[test]
fn peaks_are_picked_like_beat_this_does() {
    for case in fixtures()["peaks"].as_array().unwrap() {
        let beat: Vec<f32> = floats(&case["beat"])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let downbeat: Vec<f32> = floats(&case["downbeat"])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (beats, downbeats) = pick_beats(&beat, &downbeat);
        assert_eq!(beats, floats(&case["beats"]));
        assert_eq!(downbeats, floats(&case["downbeats"]));
    }
}

#[test]
fn recordings_are_cut_into_the_same_segments() {
    for case in fixtures()["demucs_plan"].as_array().unwrap() {
        let want: Vec<Segment> = case["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Segment {
                offset: usize_of(&s[0]),
                chunk: usize_of(&s[1]),
                start: s[2].as_i64().unwrap() as isize,
                skip: usize_of(&s[3]),
            })
            .collect();
        assert_eq!(
            demucs_plan(usize_of(&case["length"])),
            want,
            "length {}",
            case["length"]
        );
    }
    assert!(demucs_plan(0).is_empty());
}

#[test]
fn cross_fade_weights_match_the_reference() {
    for entry in fixtures()["demucs_weight"].as_array().unwrap() {
        let got = demucs_weight(usize_of(&entry[0]));
        assert_eq!(
            f64::from(got),
            entry[1].as_f64().unwrap(),
            "weight {}",
            entry[0]
        );
    }
}
