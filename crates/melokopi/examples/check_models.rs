//! Run the separation and beat models on a recording and keep the raw results (the decoded
//! sound, the spectrogram, the beats and the stems), so that `tools/export/compare_rust.py`
//! can hold them against the Python reference.
//!
//!     cargo run --release -p melokopi --example check_models -- song.wav build/onnx out/

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use melokopi::audio::{SAMPLE_RATE, decode};
use melokopi::dsp::{BEAT_RATE, LogMel};
use melokopi::resample::resample;
use melokopi::runtime::{Device, Runtime};
use melokopi::separate::Separator;
use melokopi::tempo::BeatTracker;

fn write_raw(path: &Path, channels: &[Vec<f32>; 2]) -> std::io::Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    for channel in channels {
        for value in channel {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    file.flush()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (input, models, out) = (
        Path::new(&args[1]),
        Path::new(&args[2]),
        Path::new(&args[3]),
    );
    std::fs::create_dir_all(out)?;
    let runtime = Runtime::new(Device::Cpu)?;

    let started = Instant::now();
    let song = decode(input)?;
    println!(
        "decoded {} samples in {:.1?}",
        song.len(),
        started.elapsed()
    );
    write_raw(&out.join("song.f32"), &song.channels)?;

    // The spectrogram the beat tracker looks at.
    let signal = resample(&song.to_mono(), SAMPLE_RATE, BEAT_RATE);
    let spect = LogMel::new().compute(&signal);
    let bytes: Vec<u8> = spect.iter().flat_map(|value| value.to_le_bytes()).collect();
    std::fs::write(out.join("mel.f32"), bytes)?;

    let started = Instant::now();
    let mut tracker = BeatTracker::load(&runtime, &models.join("beat_this-final0.onnx"))?;
    let (beats, downbeats) = tracker.detect(&song, &mut |_| Ok(()))?;
    println!(
        "{} beats, {} downbeats in {:.1?}",
        beats.len(),
        downbeats.len(),
        started.elapsed()
    );
    let json = format!("{{\"beats\":{beats:?},\"downbeats\":{downbeats:?}}}");
    std::fs::write(out.join("beats.json"), json)?;

    if args.get(4).map(String::as_str) != Some("--no-separate") {
        let started = Instant::now();
        let mut separator = Separator::load(&runtime, &models.join("htdemucs.onnx"))?;
        let stems = separator.separate(&song, &mut |done| {
            eprint!("\rseparating {:3.0}%", done * 100.0);
            Ok(())
        })?;
        eprintln!();
        println!("separated in {:.1?}", started.elapsed());
        write_raw(&out.join("vocals.f32"), &stems.vocals.channels)?;
        write_raw(
            &out.join("accompaniment.f32"),
            &stems.accompaniment.channels,
        )?;
    }
    Ok(())
}
