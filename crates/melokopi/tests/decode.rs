//! Decoding a compressed file with the built-in decoders.

use std::f64::consts::PI;
use std::path::Path;

use melokopi::audio::{SAMPLE_RATE, decode};

/// Level of the tone in each channel of `tone.m4a`.
const AMPLITUDE: f64 = 0.125 * std::f64::consts::FRAC_1_SQRT_2;

/// `tone.m4a` holds a quarter of a second of a 440 Hz tone, encoded as AAC by ffmpeg (which
/// lowers a mono tone by 3 dB when it spreads it over two channels):
///
/// ```text
/// ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.25 -ac 2 \
///        -c:a aac -b:a 64k -map_metadata -1 -fflags +bitexact tone.m4a
/// ```
///
/// The encoder puts 1024 samples of lead-in before the tone and pads its last block. Both must
/// be gone after decoding: the tone starts with the first sample and nothing follows it.
#[test]
fn an_aac_file_starts_with_its_first_sample() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tone.m4a");
    let song = decode(&path).expect("the file decodes");
    assert_eq!(song.len(), 11025);

    // Skip the first and last instants, where the encoder fades in and out.
    let inside = 1024..song.len() - 1024;
    for channel in &song.channels {
        let (mut signal, mut noise) = (0.0, 0.0);
        for index in inside.clone() {
            let expected =
                AMPLITUDE * (2.0 * PI * 440.0 * index as f64 / f64::from(SAMPLE_RATE)).sin();
            signal += expected * expected;
            noise += (f64::from(channel[index]) - expected).powi(2);
        }
        let snr = 10.0 * (signal / noise).log10();
        // AAC at this bit rate reaches 29 dB. A tone 1024 samples late would be below 0 dB.
        assert!(
            snr > 20.0,
            "the tone is {snr:.1} dB above its difference from the original"
        );
    }
}
