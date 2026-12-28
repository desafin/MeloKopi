//! Decode a file and write its samples as raw 32-bit floats (left channel, then right), to
//! hold the decoder against ffmpeg with `tools/export/compare_decode.py`.
//!
//!     cargo run --release -p melokopi --example check_decode -- song.mp3 song.f32

use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let song = melokopi::audio::decode(args[1].as_ref())?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(&args[2])?);
    for channel in &song.channels {
        for value in channel {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    Ok(file.flush()?)
}
