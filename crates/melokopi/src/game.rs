//! Note transcription with GAME (Generative Adaptive MIDI Extractor) ONNX models.
//!
//! The steps follow GAME's `ONNX.md` and the reference integration in OpenUtau
//! (`OpenUtau.Core/Analysis/GameOnnxBackend.cs`):
//!
//! ```text
//! encoder -> segmenter (D3PM sampling loop) -> bd2dur -> estimator
//! ```

use std::collections::{HashMap, HashSet};
use std::path::Path;

use melokopi_core::notes::{PhraseNote, RawNote, append_chunk_notes};
use melokopi_core::slicer::Slicer;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorRef};

use crate::onnx_seed::seed_random_nodes;
use crate::progress::Progress;
use crate::runtime::{ModelError, Runtime, run_error};

/// The id GAME uses when the language is unknown or has no setting of its own.
const UNIVERSAL_LANGUAGE_ID: i64 = 0;

/// Seed of the segmenter's random numbers. Any value would do; what matters is that it never
/// changes, so that the same recording gives the same notes.
const SEED: f32 = 0.0;

const FILES: [&str; 4] = ["encoder", "segmenter", "bd2dur", "estimator"];

/// How the note model is run.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeOptions {
    /// Language of the singing, if GAME has a setting for it.
    pub language: Option<String>,
    /// Sampling steps of the segmenter. More is slower and can be more accurate.
    pub steps: usize,
    pub boundary_threshold: f32,
    pub boundary_radius_seconds: f64,
    pub presence_threshold: f32,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            steps: 8,
            boundary_threshold: 0.2,
            boundary_radius_seconds: 0.02,
            presence_threshold: 0.2,
        }
    }
}

/// One of GAME's four graphs, and the inputs it wants.
struct Graph {
    name: &'static str,
    session: Session,
    inputs: HashSet<String>,
}

impl Graph {
    fn new(name: &'static str, session: Session) -> Self {
        let inputs = session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect();
        Self {
            name,
            session,
            inputs,
        }
    }

    /// Run the graph with those of `feeds` it asks for.
    fn run<'v>(
        &mut self,
        feeds: Vec<(&'static str, SessionInputValue<'v>)>,
    ) -> Result<ort::session::SessionOutputs<'_>, ModelError> {
        let offered: HashSet<&str> = feeds.iter().map(|(name, _)| *name).collect();
        if let Some(missing) = self
            .inputs
            .iter()
            .find(|name| !offered.contains(name.as_str()))
        {
            return Err(ModelError::Run {
                what: "the note model",
                reason: format!(
                    "{}.onnx expects an input MeloKopi does not provide: {missing}",
                    self.name
                ),
            });
        }
        let wanted: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'v>)> = feeds
            .into_iter()
            .filter(|(name, _)| self.inputs.contains(*name))
            .map(|(name, value)| (name.into(), value))
            .collect();
        self.session
            .run(wanted)
            .map_err(run_error("the note model"))
    }
}

/// Turns a solo vocal recording into notes.
pub struct GameTranscriber {
    sample_rate: u32,
    timestep: f64,
    languages: HashMap<String, i64>,
    /// Whether the segmenter is run once per sampling step, or once in all.
    looped: bool,
    encoder: Graph,
    segmenter: Graph,
    bd2dur: Graph,
    estimator: Graph,
}

impl GameTranscriber {
    /// Load the model in `model_dir`: `config.json` and the four graphs.
    pub fn load(runtime: &Runtime, model_dir: &Path) -> Result<Self, ModelError> {
        let config_path = model_dir.join("config.json");
        let unreadable = |reason: String| ModelError::Unreadable {
            path: config_path.display().to_string(),
            reason,
        };
        let text = std::fs::read_to_string(&config_path).map_err(|e| unreadable(e.to_string()))?;
        let config: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| unreadable(e.to_string()))?;
        let languages = config["languages"]
            .as_object()
            .map(|map| {
                map.iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_i64()?)))
                    .collect()
            })
            .unwrap_or_default();

        let load = |name: &'static str| -> Result<Graph, ModelError> {
            let path = model_dir.join(format!("{name}.onnx"));
            if name != "segmenter" {
                return Ok(Graph::new(name, runtime.load(&path)?));
            }
            // The segmenter draws random numbers. Give them a fixed seed, so that the same
            // recording gives the same notes every time.
            let bytes = std::fs::read(&path).map_err(|e| ModelError::Unreadable {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?;
            let seeded = seed_random_nodes(&bytes, SEED).map_err(|e| ModelError::Load {
                what: "segmenter.onnx".into(),
                reason: e.to_string(),
            })?;
            let session =
                runtime.load_bytes("segmenter.onnx", seeded.as_deref().unwrap_or(&bytes))?;
            Ok(Graph::new(name, session))
        };
        let [encoder, segmenter, bd2dur, estimator] = FILES;
        Ok(Self {
            sample_rate: config["samplerate"].as_u64().unwrap_or(44100) as u32,
            timestep: config["timestep"].as_f64().unwrap_or(0.01),
            languages,
            looped: config["loop"].as_bool().unwrap_or(true),
            encoder: load(encoder)?,
            segmenter: load(segmenter)?,
            bd2dur: load(bd2dur)?,
            estimator: load(estimator)?,
        })
    }

    /// Sample rate of the recordings the model takes.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether the model has a setting of its own for a language.
    pub fn has_language(&self, language: &str) -> bool {
        self.languages.contains_key(language)
    }

    fn language_id(&self, language: Option<&str>) -> i64 {
        language
            .and_then(|l| self.languages.get(l))
            .copied()
            .unwrap_or(UNIVERSAL_LANGUAGE_ID)
    }

    /// Transcribe a mono recording sampled at [`GameTranscriber::sample_rate`].
    pub fn transcribe(
        &mut self,
        mono: &[f32],
        options: &TranscribeOptions,
        progress: Progress,
    ) -> Result<Vec<RawNote>, ModelError> {
        let slicer = Slicer::new(self.sample_rate).map_err(|e| ModelError::Run {
            what: "the note model",
            reason: e.to_string(),
        })?;
        let chunks = slicer.slice(mono);
        let language_id = self.language_id(options.language.as_deref());
        let radius =
            ((options.boundary_radius_seconds / self.timestep).round_ties_even() as i64).max(1);
        let total = chunks.iter().map(|c| c.len).sum::<usize>().max(1);
        let mut done = 0;
        let mut notes = Vec::new();
        for chunk in &chunks {
            done += chunk.len;
            // Slivers under 50 ms hold no note.
            if chunk.len >= (self.sample_rate / 20) as usize {
                let samples = &mono[chunk.start..chunk.start + chunk.len];
                let phrase = self.transcribe_chunk(samples, language_id, radius, options)?;
                append_chunk_notes(&mut notes, chunk, &phrase, self.sample_rate);
            }
            progress(done as f32 / total as f32)?;
        }
        Ok(notes)
    }

    /// The notes of one phrase, in order.
    fn transcribe_chunk(
        &mut self,
        samples: &[f32],
        language_id: i64,
        radius: i64,
        options: &TranscribeOptions,
    ) -> Result<Vec<PhraseNote>, ModelError> {
        let failed = run_error("the note model");
        let scalar = |value: f32| Tensor::from_array(((), vec![value])).map_err(&failed);

        let waveform =
            TensorRef::from_array_view(([1, samples.len()], samples)).map_err(&failed)?;
        let duration = samples.len() as f32 / self.sample_rate as f32;
        let duration = Tensor::from_array(([1usize], vec![duration])).map_err(&failed)?;
        let encoded = self.encoder.run(vec![
            ("waveform", waveform.into()),
            ("duration", duration.into()),
        ])?;
        let (x_seg, x_est, mask_t) = (&encoded["x_seg"], &encoded["x_est"], &encoded["maskT"]);
        let frames = mask_t
            .shape()
            .iter()
            .map(|&d| d as usize)
            .product::<usize>();

        // Where the notes begin and end: starting from no boundaries, the segmenter refines
        // its guess once per step.
        let language = Tensor::from_array(([1usize], vec![language_id])).map_err(&failed)?;
        let threshold = scalar(options.boundary_threshold)?;
        let radius = Tensor::from_array(((), vec![radius])).map_err(&failed)?;
        let known = Tensor::from_array(([1, frames], vec![false; frames])).map_err(&failed)?;
        let mut boundaries = vec![false; frames];
        let steps = if self.looped { options.steps } else { 1 };
        for step in 0..steps {
            let previous = Tensor::from_array(([1, frames], boundaries)).map_err(&failed)?;
            let t = Tensor::from_array(([1usize], vec![step as f32 / steps as f32]))
                .map_err(&failed)?;
            let outputs = self.segmenter.run(vec![
                ("x_seg", x_seg.into()),
                ("known_boundaries", (&known).into()),
                ("prev_boundaries", previous.into()),
                ("maskT", mask_t.into()),
                ("language", (&language).into()),
                ("threshold", (&threshold).into()),
                ("radius", (&radius).into()),
                ("t", t.into()),
            ])?;
            let (_, values) = outputs["boundaries"]
                .try_extract_tensor::<bool>()
                .map_err(&failed)?;
            boundaries = values.to_vec();
        }
        let boundaries = Tensor::from_array(([1, frames], boundaries)).map_err(&failed)?;

        // How long each note lasts,
        let timed = self.bd2dur.run(vec![
            ("boundaries", (&boundaries).into()),
            ("maskT", mask_t.into()),
        ])?;
        let mask_n = &timed["maskN"];
        // and whether it is sung, and at what pitch.
        let threshold = scalar(options.presence_threshold)?;
        let estimated = self.estimator.run(vec![
            ("x_est", x_est.into()),
            ("boundaries", (&boundaries).into()),
            ("maskT", mask_t.into()),
            ("maskN", mask_n.into()),
            ("threshold", threshold.into()),
        ])?;

        let (_, durations) = timed["durations"]
            .try_extract_tensor::<f32>()
            .map_err(&failed)?;
        let (_, valid) = mask_n.try_extract_tensor::<bool>().map_err(&failed)?;
        let (_, presence) = estimated["presence"]
            .try_extract_tensor::<bool>()
            .map_err(&failed)?;
        let (_, scores) = estimated["scores"]
            .try_extract_tensor::<f32>()
            .map_err(&failed)?;
        Ok((0..valid.len())
            .filter(|&i| valid[i])
            .map(|i| PhraseNote::new(f64::from(durations[i]), f64::from(scores[i]), presence[i]))
            .collect())
    }
}
