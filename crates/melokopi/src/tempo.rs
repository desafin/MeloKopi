//! Beat and downbeat detection with Beat This!.
//!
//! The network is the `final0` checkpoint of Beat This!, exported to ONNX by
//! `tools/export/export_beat_this.py`. What surrounds it follows `tools/export/reference.py`.

use std::path::Path;

use ort::session::Session;
use ort::value::TensorRef;

use crate::audio::{Audio, SAMPLE_RATE};
use crate::dsp::{BEAT_BORDER, BEAT_MELS, BEAT_RATE, LogMel, beat_plan, pick_beats};
use crate::progress::Progress;
use crate::resample::resample;
use crate::runtime::{ModelError, Runtime, run_error};

/// The Beat This! beat tracker.
pub struct BeatTracker {
    session: Session,
}

impl BeatTracker {
    pub fn load(runtime: &Runtime, model: &Path) -> Result<Self, ModelError> {
        Ok(Self {
            session: runtime.load(model)?,
        })
    }

    /// Beat and downbeat times of a song, in seconds.
    pub fn detect(
        &mut self,
        song: &Audio,
        progress: Progress,
    ) -> Result<(Vec<f64>, Vec<f64>), ModelError> {
        let signal = resample(&song.to_mono(), SAMPLE_RATE, BEAT_RATE);
        let spect = LogMel::new().compute(&signal);
        let session = &mut self.session;
        let mut run = |piece: &[f32]| -> Result<(Vec<f32>, Vec<f32>), ModelError> {
            let failed = run_error("Beat This!");
            let frames = piece.len() / BEAT_MELS;
            let spect =
                TensorRef::from_array_view(([1, frames, BEAT_MELS], piece)).map_err(&failed)?;
            let outputs = session
                .run(ort::inputs!["spect" => spect])
                .map_err(&failed)?;
            let (_, beat) = outputs["beat"]
                .try_extract_tensor::<f32>()
                .map_err(&failed)?;
            let (_, downbeat) = outputs["downbeat"]
                .try_extract_tensor::<f32>()
                .map_err(&failed)?;
            Ok((beat.to_vec(), downbeat.to_vec()))
        };
        let (beat, downbeat) = logits_with(&mut run, &spect, progress)?;
        Ok(pick_beats(&beat, &downbeat))
    }
}

/// The network: takes a piece of the spectrogram and returns a beat and a downbeat logit for
/// each of its frames.
type Network<'a> = &'a mut dyn FnMut(&[f32]) -> Result<(Vec<f32>, Vec<f32>), ModelError>;

/// Beat and downbeat logits for every frame of a spectrogram, as
/// `beat_this.inference.split_predict_aggregate` computes them.
pub(crate) fn logits_with(
    run: Network,
    spect: &[f32],
    progress: Progress,
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    let total = spect.len() / BEAT_MELS;
    let mut beat = vec![-1000.0f32; total];
    let mut downbeat = vec![-1000.0f32; total];
    let plan = beat_plan(total);
    // Later chunks first, so that where two overlap the earlier one has the last word.
    for (number, chunk) in plan.iter().rev().enumerate() {
        let frames = chunk.left + (chunk.hi - chunk.lo) + chunk.right;
        let mut piece = vec![0.0f32; frames * BEAT_MELS];
        piece[chunk.left * BEAT_MELS..][..(chunk.hi - chunk.lo) * BEAT_MELS]
            .copy_from_slice(&spect[chunk.lo * BEAT_MELS..chunk.hi * BEAT_MELS]);
        let (b, d) = run(&piece)?;
        if b.len() != frames || d.len() != frames {
            return Err(ModelError::Run {
                what: "Beat This!",
                reason: "the model returned data of an unexpected size".into(),
            });
        }
        // What the model says about the first and last frames of a chunk is not used.
        let keep = frames.saturating_sub(2 * BEAT_BORDER);
        let first = (chunk.start + BEAT_BORDER as isize) as usize;
        beat[first..first + keep].copy_from_slice(&b[BEAT_BORDER..BEAT_BORDER + keep]);
        downbeat[first..first + keep].copy_from_slice(&d[BEAT_BORDER..BEAT_BORDER + keep]);
        progress((number + 1) as f32 / plan.len() as f32)?;
    }
    Ok((beat, downbeat))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for the network that answers each frame with its first mel value, so that
    /// the result shows which chunk every frame was taken from.
    fn first_band(piece: &[f32]) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let beat: Vec<f32> = piece.chunks(BEAT_MELS).map(|frame| frame[0]).collect();
        let downbeat = beat.iter().map(|v| -v).collect();
        Ok((beat, downbeat))
    }

    #[test]
    fn every_frame_gets_its_answer_from_exactly_one_chunk() {
        for total in [1, 40, 1488, 1489, 1500, 4000, 8573] {
            // Frame i holds the value i + 1 in its first band.
            let mut spect = vec![0.0f32; total * BEAT_MELS];
            for (i, frame) in spect.chunks_mut(BEAT_MELS).enumerate() {
                frame[0] = (i + 1) as f32;
            }
            let (beat, downbeat) = logits_with(&mut first_band, &spect, &mut |_| Ok(())).unwrap();
            let expected: Vec<f32> = (1..=total).map(|i| i as f32).collect();
            assert_eq!(beat, expected, "total {total}");
            assert!(downbeat.iter().zip(&expected).all(|(d, e)| *d == -e));
        }
    }

    #[test]
    fn an_empty_spectrogram_has_no_beats() {
        let (beat, downbeat) = logits_with(&mut first_band, &[], &mut |_| Ok(())).unwrap();
        assert!(beat.is_empty() && downbeat.is_empty());
    }
}
