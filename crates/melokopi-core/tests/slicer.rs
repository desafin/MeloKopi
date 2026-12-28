//! Cutting a recording into phrases. Ported from `tests/test_slicer.py`.

mod support;

use melokopi_core::slicer::{Slicer, SlicerError, SlicerOptions};

const RATE: u32 = 16000;

fn tone(seconds: f64) -> Vec<f32> {
    support::tone(RATE, seconds, 0.3, 220.0)
}

fn quiet_tone(seconds: f64, amplitude: f64) -> Vec<f32> {
    support::tone(RATE, seconds, amplitude, 220.0)
}

fn silence(seconds: f64) -> Vec<f32> {
    support::silence(RATE, seconds)
}

fn seconds(samples: usize) -> f64 {
    samples as f64 / f64::from(RATE)
}

#[test]
fn cuts_at_silences_and_keeps_offsets_exact() {
    let signal = [
        silence(0.8),
        tone(2.0),
        silence(1.0),
        tone(3.0),
        silence(0.6),
        tone(1.5),
        silence(1.0),
    ]
    .concat();
    let chunks = Slicer::new(RATE).unwrap().slice(&signal);

    assert_eq!(chunks.len(), 3);
    for chunk in &chunks {
        assert!(!chunk.forced);
        // A chunk is a range of the source at the offset it reports.
        assert!(chunk.end() <= signal.len());
    }
    // Each phrase is found, with at most 100 ms of silence kept on either side.
    for (chunk, (true_start, true_end)) in chunks.iter().zip([(0.8, 2.8), (3.8, 6.8), (7.4, 8.9)]) {
        let (start, end) = (seconds(chunk.start), seconds(chunk.end()));
        assert!(true_start - 0.13 <= start && start <= true_start + 0.03);
        assert!(true_end - 0.03 <= end && end <= true_end + 0.13);
    }
}

#[test]
fn short_recording_is_one_chunk() {
    let signal = tone(0.6);
    let chunks = Slicer::new(RATE).unwrap().slice(&signal);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].start, 0);
    assert_eq!(chunks[0].len, signal.len());
}

#[test]
fn empty_recording() {
    assert!(Slicer::new(RATE).unwrap().slice(&[]).is_empty());
}

#[test]
fn long_phrase_is_cut_at_its_quietest_point() {
    // 50 s without silence, but with a dip in level around 22 s.
    let signal = [tone(22.0), quiet_tone(0.3, 0.02), tone(27.7)].concat();
    let slicer = Slicer::new(RATE).unwrap(); // phrases of at most 30 s
    let chunks = slicer.slice(&signal);

    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks.iter().map(|c| c.forced).collect::<Vec<_>>(),
        [false, true]
    );
    assert!((22.0..=22.3).contains(&seconds(chunks[1].start)));
    assert_eq!(chunks[0].end(), chunks[1].start);
    assert!(chunks.iter().all(|c| c.len <= 30 * RATE as usize));
    assert!(chunks.iter().map(|c| c.len).sum::<usize>() <= signal.len());
}

#[test]
fn very_long_phrase_is_cut_repeatedly() {
    let options = SlicerOptions {
        max_length: 10000,
        ..SlicerOptions::default()
    };
    let chunks = Slicer::with_options(RATE, options)
        .unwrap()
        .slice(&tone(47.0));
    assert!(chunks.len() >= 5);
    assert!(chunks.iter().all(|c| c.len <= 10 * RATE as usize));
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].end(), pair[1].start);
        assert!(pair[1].forced);
    }
}

#[test]
fn settings_that_cannot_work_are_refused() {
    let with = |change: fn(&mut SlicerOptions)| {
        let mut options = SlicerOptions::default();
        change(&mut options);
        Slicer::with_options(RATE, options)
    };
    assert_eq!(
        with(|o| o.min_interval = 2000),
        Err(SlicerError::LengthOrder)
    );
    assert_eq!(with(|o| o.hop_size = 300), Err(SlicerError::LengthOrder));
    assert_eq!(with(|o| o.max_sil_kept = 10), Err(SlicerError::SilenceKept));
    assert_eq!(with(|o| o.max_length = 1999), Err(SlicerError::MaxLength));
    assert!(with(|o| o.max_length = 2000).is_ok());
    // At 20 samples per second a 20 ms hop is less than one sample.
    assert_eq!(
        Slicer::new(20),
        Err(SlicerError::SampleRate { hop_size: 20 })
    );
}
