//! The whole conversion: song file in, OpenUtau project out.

use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use melokopi_core::midi::{self, MidiError};
use melokopi_core::notes::{RawNote, drop_faint_notes};
use melokopi_core::timeline::{GridError, GridFit, TickNote, fit_grid, to_tick_notes};
use melokopi_core::ustx::{self, Project, WaveTrack};

use crate::audio::{self, Audio, AudioError, SAMPLE_RATE};
use crate::game::{GameTranscriber, TranscribeOptions};
use crate::models::{self, Fetch, ModelSpec, NoteModel};
use crate::progress::Cancelled;
use crate::resample::resample;
use crate::runtime::{Device, ModelError, Runtime};
use crate::separate::Separator;
use crate::tempo::BeatTracker;

/// Languages the user can name. GAME has settings of its own for some; the rest use its
/// language-independent mode.
pub const LANGUAGES: [&str; 5] = ["ja", "en", "ko", "zh", "yue"];

/// Lyric put on every note when the language has no placeholder of its own.
pub const FALLBACK_LYRIC: &str = "la";

/// The placeholder lyric for a language: one that its usual phonemizers can sing as typed.
pub fn default_lyric(language: Option<&str>) -> &'static str {
    match language {
        Some("ja") => "ら",
        Some("ko") => "라",
        _ => FALLBACK_LYRIC,
    }
}

/// What to convert, and how.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The song file.
    pub input: PathBuf,
    /// Where the project folder is created.
    pub output_dir: PathBuf,
    /// Language of the singing, one of [`LANGUAGES`].
    pub language: Option<String>,
    pub model: NoteModel,
    /// Tempo of the song, if the detected one is wrong.
    pub bpm: Option<f64>,
    /// Follow the beats with a tempo map (`Some(true)`), use one tempo (`Some(false)`), or
    /// decide from the recording (`None`).
    pub tempo_map: Option<bool>,
    /// Snap notes to this note value, e.g. 16 for sixteenth notes.
    pub quantize: Option<u32>,
    /// Lyric put on every note. The language's placeholder when `None` or empty.
    pub lyric: Option<String>,
    /// Semitones to shift every note by.
    pub transpose: i32,
    /// Separate the vocals from the accompaniment first. Off when the input is a solo vocal.
    pub separate: bool,
    /// Keep notes far quieter than the rest instead of dropping them as leaked accompaniment.
    pub keep_faint: bool,
    /// Also write the melody as a MIDI file.
    pub midi: bool,
    pub device: Device,
    /// Sampling steps of the note model.
    pub steps: usize,
}

impl Options {
    pub fn new(input: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            output_dir: PathBuf::from("melokopi-out"),
            language: None,
            model: NoteModel::default(),
            bpm: None,
            tempo_map: None,
            quantize: None,
            lyric: None,
            transpose: 0,
            separate: true,
            keep_faint: false,
            midi: false,
            device: Device::default(),
            steps: 8,
        }
    }

    /// Name of the project: the song's file name, made safe for every file system.
    pub fn project_name(&self) -> String {
        let stem = self
            .input
            .file_stem()
            .map(|s| s.to_string_lossy())
            .unwrap_or_default();
        let cleaned: String = stem
            .chars()
            .map(|c| {
                if c.is_control() || r#"\/:*?"<>|"#.contains(c) {
                    '_'
                } else {
                    c
                }
            })
            .collect();
        let cleaned = cleaned.trim_matches([' ', '.']);
        if cleaned.is_empty() {
            "song".into()
        } else {
            cleaned.into()
        }
    }

    /// The folder the project is written to.
    pub fn project_dir(&self) -> PathBuf {
        self.output_dir.join(self.project_name())
    }
}

/// A part of the conversion.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    Reading {
        file: String,
    },
    Downloading(&'static ModelSpec),
    Separating,
    Transcribing {
        model: NoteModel,
        device: &'static str,
    },
    FindingTempo,
    Writing,
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Step::Reading { file } => write!(f, "Reading {file}"),
            Step::Downloading(spec) => {
                write!(
                    f,
                    "Downloading {} ({} MB) from {}",
                    spec.title, spec.size_mb, spec.source
                )
            }
            Step::Separating => f.write_str("Separating vocals from the accompaniment (Demucs)"),
            Step::Transcribing { model, device } => {
                write!(f, "Transcribing notes (GAME {}, {device})", model.name())
            }
            Step::FindingTempo => f.write_str("Finding the tempo (Beat This!)"),
            Step::Writing => f.write_str("Writing the project"),
        }
    }
}

/// News from a running conversion.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A new step has begun.
    Step(Step),
    /// The share of the current step that is done, between 0 and 1.
    Progress(f32),
}

/// Receives the [`Event`]s of a conversion. Returning [`Cancelled`] stops it.
pub type Report<'a> = &'a mut dyn FnMut(Event) -> Result<(), Cancelled>;

/// Something the user should know about the result.
#[derive(Debug, Clone, PartialEq)]
pub enum Warning {
    /// The note model has no setting for the language; its universal mode was used.
    NoLanguageSetting {
        language: String,
    },
    /// Notes far quieter than the rest were dropped.
    FaintNotesDropped {
        count: usize,
    },
    NoNotes,
    /// Too few beats to measure a tempo; `bpm` was assumed.
    TooFewBeats {
        bpm: f64,
    },
    /// The tempo wanders, so a tempo map follows the beats.
    FollowsBeats,
    /// One tempo was asked for but does not fit; beats stray from the grid.
    Unsteady {
        residual_ms: f64,
    },
    /// The beat tracker was unsure; `bpm` is what `agreement` of its beats agree on.
    UnsureTempo {
        bpm: f64,
        agreement: f64,
    },
}

/// The message of each warning, as the command line shows it.
impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Warning::NoLanguageSetting { language } => write!(
                f,
                "The note model has no dedicated setting for '{language}'; its \
                 language-independent mode was used."
            ),
            Warning::FaintNotesDropped { count } => write!(
                f,
                "Dropped {count} very faint note{}, most likely accompaniment heard through \
                 the separated vocal. Use --keep-faint to keep them.",
                if *count > 1 { "s" } else { "" }
            ),
            Warning::NoNotes => {
                f.write_str("No sung notes were found. Is there a voice in this recording?")
            }
            Warning::TooFewBeats { bpm } => write!(
                f,
                "Too few beats were detected to measure the tempo; {} BPM was assumed. Set it \
                 with --bpm if you know it.",
                general(*bpm)
            ),
            Warning::FollowsBeats => f.write_str(
                "The tempo of this recording is not steady, so the project follows its beats \
                 with a tempo map. Use --tempo-map off to get one fixed tempo instead.",
            ),
            Warning::Unsteady { residual_ms } => write!(
                f,
                "One fixed tempo does not fit this recording (beats stray {residual_ms:.0} ms \
                 from the grid on average), so the grid lines drift. Notes and audio still \
                 line up."
            ),
            Warning::UnsureTempo { bpm, agreement } => write!(
                f,
                "The beat tracker was unsure in places; {} BPM is the tempo that {:.0}% of its \
                 beats agree on. Set --bpm if the grid looks wrong.",
                general(*bpm),
                agreement * 100.0
            ),
        }
    }
}

/// A number with up to six significant digits and no trailing zeros, like C's `%g`:
/// 120, 147.239, 98.5.
pub fn general(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return value.to_string();
    }
    let magnitude = value.abs().log10().floor() as i32;
    let decimals = (5 - magnitude).clamp(0, 17) as usize;
    let text = format!("{value:.decimals$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text
    }
}

/// The conversion did not finish.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Model(ModelError),
    #[error("The tempo grid could not be made: {0}")]
    Grid(#[from] GridError),
    #[error("Could not write {path}: {reason}")]
    Write { path: PathBuf, reason: String },
    #[error("Cancelled")]
    Cancelled,
}

impl From<ModelError> for Error {
    fn from(error: ModelError) -> Self {
        match error {
            ModelError::Cancelled => Error::Cancelled,
            other => Error::Model(other),
        }
    }
}

impl From<Cancelled> for Error {
    fn from(_: Cancelled) -> Self {
        Error::Cancelled
    }
}

/// What a conversion produced.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The `.ustx` file.
    pub project: PathBuf,
    /// Every file written, the project first.
    pub files: Vec<PathBuf>,
    /// The notes of the project.
    pub notes: Vec<TickNote>,
    pub fit: GridFit,
    /// The lyric on every note.
    pub lyric: String,
    /// How long the conversion took.
    pub seconds: f64,
    pub warnings: Vec<Warning>,
    /// What the models found, before it was placed on the grid.
    pub heard: Heard,
}

/// What the models found in a recording, in seconds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Heard {
    /// Every note of the note model.
    pub raw_notes: Vec<RawNote>,
    /// The notes left after the faint ones were dropped.
    pub notes: Vec<RawNote>,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
}

/// Convert one song. `report` is told what is going on, and can stop the conversion.
pub fn run(options: &Options, report: Report) -> Result<Outcome, Error> {
    let started = Instant::now();
    let mut warnings = Vec::new();

    let file = options
        .input
        .file_name()
        .unwrap_or(options.input.as_os_str());
    report(Event::Step(Step::Reading {
        file: file.to_string_lossy().into(),
    }))?;
    let song = audio::decode(&options.input)?;

    // Fetch what is missing before the long work begins.
    let runtime = Runtime::new(options.device)?;
    let mut fetch = |spec: &'static ModelSpec| {
        models::ensure(spec, &mut |news| match news {
            Fetch::Started(spec) => report(Event::Step(Step::Downloading(spec))),
            Fetch::Progress(done) => report(Event::Progress(done)),
        })
    };
    let separation_model = if options.separate {
        Some(fetch(&models::SEPARATION)?)
    } else {
        None
    };
    let note_model = fetch(options.model.spec())?;
    let beat_model = fetch(&models::BEATS)?;

    let name = options.project_name();
    let out_dir = options.project_dir();
    let mut tidy = Tidy::before_creating(&out_dir);
    std::fs::create_dir_all(&out_dir).map_err(|e| write_error(&out_dir, e))?;
    let mut files = Vec::new();
    let mut waves = Vec::new();
    let mut keep_wave = |file: &str, track: &str, sound: &Audio, muted: bool| {
        let path = out_dir.join(file);
        audio::write_wav(&path, &[&sound.channels[0], &sound.channels[1]])?;
        files.push(path);
        let length_ms = sound.duration_seconds() * 1000.0;
        waves.push(WaveTrack::new(track, file, length_ms).muted(muted));
        Ok::<(), Error>(())
    };

    let stems;
    let vocals = match separation_model {
        Some(model) => {
            report(Event::Step(Step::Separating))?;
            let mut separator = Separator::load(&runtime, &model)?;
            stems = separator.separate(&song, &mut |done| report(Event::Progress(done)))?;
            keep_wave(
                "instrumental.wav",
                "Instrumental",
                &stems.accompaniment,
                false,
            )?;
            keep_wave(
                "vocals.wav",
                "Original vocal (reference)",
                &stems.vocals,
                true,
            )?;
            &stems.vocals
        }
        None => {
            keep_wave("vocals.wav", "Original vocal (reference)", &song, true)?;
            &song
        }
    };

    let mut transcriber = GameTranscriber::load(&runtime, &note_model)?;
    if let Some(language) = &options.language
        && !transcriber.has_language(language)
    {
        warnings.push(Warning::NoLanguageSetting {
            language: language.clone(),
        });
    }
    let step = Step::Transcribing {
        model: options.model,
        device: runtime.device(),
    };
    report(Event::Step(step))?;
    let rate = transcriber.sample_rate();
    let mut mono = resample(&vocals.to_mono(), SAMPLE_RATE, rate);
    audio::normalize_level(&mut mono, 0.8);
    let settings = TranscribeOptions {
        language: options.language.clone(),
        steps: options.steps,
        ..TranscribeOptions::default()
    };
    let raw_notes =
        transcriber.transcribe(&mono, &settings, &mut |done| report(Event::Progress(done)))?;
    drop(transcriber);
    let heard_notes = if options.separate && !options.keep_faint {
        let (kept, faint) = drop_faint_notes(&raw_notes, &mono, rate);
        if faint > 0 {
            warnings.push(Warning::FaintNotesDropped { count: faint });
        }
        kept
    } else {
        raw_notes.clone()
    };
    if heard_notes.is_empty() {
        warnings.push(Warning::NoNotes);
    }

    report(Event::Step(Step::FindingTempo))?;
    let mut tracker = BeatTracker::load(&runtime, &beat_model)?;
    let (beats, downbeats) = tracker.detect(&song, &mut |done| report(Event::Progress(done)))?;
    drop(tracker);
    let fit = fit_grid(&beats, &downbeats, options.bpm, options.tempo_map)?;
    if fit.beat_count < 8 {
        warnings.push(Warning::TooFewBeats {
            bpm: fit.grid.bpm(),
        });
    } else if fit.follows_beats && options.tempo_map.is_none() {
        warnings.push(Warning::FollowsBeats);
    } else if !fit.steady && !fit.follows_beats {
        warnings.push(Warning::Unsteady {
            residual_ms: fit.residual_ms,
        });
    } else if let Some(agreement) = fit.agreement {
        warnings.push(Warning::UnsureTempo {
            bpm: fit.grid.bpm(),
            agreement,
        });
    }

    report(Event::Step(Step::Writing))?;
    let notes = to_tick_notes(&heard_notes, &fit.grid, options.quantize, options.transpose)?;
    let lyric = match options.lyric.as_deref() {
        Some(lyric) if !lyric.is_empty() => lyric.to_string(),
        _ => default_lyric(options.language.as_deref()).to_string(),
    };
    let project_path = out_dir.join(format!("{name}.ustx"));
    let project = Project::new(name.as_str(), fit.grid.clone(), notes.clone())
        .lyric(&lyric)
        .wave_tracks(waves);
    ustx::write(&project_path, &project).map_err(|e| write_error(&project_path, e))?;
    files.insert(0, project_path.clone());
    if options.midi {
        let path = out_dir.join(format!("{name}.mid"));
        midi::write(&path, &notes, &fit.grid, &lyric).map_err(|e| match e {
            MidiError::Io(e) => write_error(&path, e),
            other => Error::Write {
                path: path.clone(),
                reason: other.to_string(),
            },
        })?;
        files.push(path);
    }

    tidy.keep();
    Ok(Outcome {
        project: project_path,
        files,
        notes,
        fit,
        lyric,
        seconds: started.elapsed().as_secs_f64(),
        warnings,
        heard: Heard {
            raw_notes,
            notes: heard_notes,
            beats,
            downbeats,
        },
    })
}

/// Removes the folders a conversion made if it ends before anything was written into them.
struct Tidy {
    /// The folders that did not exist before, innermost first.
    created: Vec<PathBuf>,
}

impl Tidy {
    fn before_creating(folder: &Path) -> Self {
        let missing = folder
            .ancestors()
            .take_while(|path| !path.as_os_str().is_empty());
        Self {
            created: missing
                .take_while(|path| !path.exists())
                .map(Path::to_path_buf)
                .collect(),
        }
    }

    /// The conversion succeeded: leave everything in place.
    fn keep(&mut self) {
        self.created.clear();
    }
}

impl Drop for Tidy {
    fn drop(&mut self) {
        for folder in &self.created {
            // Fails, as it should, for a folder that has something in it.
            let _ = std::fs::remove_dir(folder);
        }
    }
}

fn write_error(path: &Path, error: std::io::Error) -> Error {
    Error::Write {
        path: path.to_path_buf(),
        reason: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_names_are_safe_file_names() {
        let name = |input: &str| Options::new(input).project_name();
        assert_eq!(name("/music/My Song.mp3"), "My Song");
        assert_eq!(name("a:b?c*.wav"), "a_b_c_");
        assert_eq!(name("노래 (cover).flac"), "노래 (cover)");
        assert_eq!(name("archive.tar.gz"), "archive.tar");
        assert_eq!(name(" . .wav"), "song");
        assert_eq!(name("tab\there.wav"), "tab_here");
        assert_eq!(
            Options::new("x/y.wav").project_dir(),
            Path::new("melokopi-out/y")
        );
    }

    #[test]
    fn empty_folders_of_an_unfinished_conversion_are_removed() {
        let root = std::env::temp_dir().join(format!("melokopi-tidy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Nothing was written: both new folders go, the one that was there stays.
        let project = root.join("melokopi-out").join("song");
        let tidy = Tidy::before_creating(&project);
        std::fs::create_dir_all(&project).unwrap();
        drop(tidy);
        assert!(!root.join("melokopi-out").exists());
        assert!(root.exists());

        // A file was written: its folder stays.
        let tidy = Tidy::before_creating(&project);
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(project.join("vocals.wav"), b"sound").unwrap();
        drop(tidy);
        assert!(project.join("vocals.wav").exists());

        // The conversion succeeded: an empty folder stays too.
        let other = root.join("melokopi-out").join("other");
        let mut tidy = Tidy::before_creating(&other);
        std::fs::create_dir_all(&other).unwrap();
        tidy.keep();
        drop(tidy);
        assert!(other.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn numbers_read_like_percent_g() {
        assert_eq!(general(120.0), "120");
        assert_eq!(general(147.2391234), "147.239");
        assert_eq!(general(98.5), "98.5");
        assert_eq!(general(99.999999), "100");
        assert_eq!(general(0.5), "0.5");
        assert_eq!(general(0.0), "0");
    }

    #[test]
    fn warnings_read_like_the_reference() {
        assert_eq!(
            Warning::FaintNotesDropped { count: 1 }.to_string(),
            "Dropped 1 very faint note, most likely accompaniment heard through the separated \
             vocal. Use --keep-faint to keep them."
        );
        assert!(
            Warning::FaintNotesDropped { count: 3 }
                .to_string()
                .contains("3 very faint notes,")
        );
        assert_eq!(
            Warning::UnsureTempo {
                bpm: 147.239,
                agreement: 0.874
            }
            .to_string(),
            "The beat tracker was unsure in places; 147.239 BPM is the tempo that 87% of its \
             beats agree on. Set --bpm if the grid looks wrong."
        );
        assert!(
            Warning::Unsteady { residual_ms: 61.7 }
                .to_string()
                .contains("stray 62 ms")
        );
        assert!(
            Warning::TooFewBeats { bpm: 120.0 }
                .to_string()
                .contains("; 120 BPM was assumed")
        );
    }

    #[test]
    fn lyrics_fit_the_language() {
        assert_eq!(default_lyric(Some("ja")), "ら");
        assert_eq!(default_lyric(Some("ko")), "라");
        assert_eq!(default_lyric(Some("en")), "la");
        assert_eq!(default_lyric(None), "la");
    }

    #[test]
    fn steps_say_what_they_do() {
        let step = Step::Transcribing {
            model: NoteModel::Medium,
            device: "cpu",
        };
        assert_eq!(step.to_string(), "Transcribing notes (GAME medium, cpu)");
        assert_eq!(
            Step::Downloading(NoteModel::Small.spec()).to_string(),
            "Downloading the GAME small note model (43 MB) from https://github.com/openvpi/GAME"
        );
    }
}
