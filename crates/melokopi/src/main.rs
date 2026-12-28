//! The `melokopi` command.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::error::ErrorKind;
use clap::{CommandFactory, Parser, ValueEnum};
use melokopi::models::{self, NoteModel};
use melokopi::pipeline::{self, Event, LANGUAGES, Options, Outcome, Step};
use melokopi::progress::Cancelled;
use melokopi::runtime::Device;
use melokopi_core::timeline::tone_name;

/// Turn the vocal melody of a song into an OpenUtau project (.ustx) with the notes, the tempo,
/// and the accompaniment on a backing track.
#[derive(Parser)]
#[command(
    name = "melokopi",
    version,
    after_help = "Models are downloaded on first use. Several of them are licensed for \
                  non-commercial use only; see THIRD_PARTY_NOTICES.md."
)]
struct Args {
    /// Song file: mp3, m4a, flac, ogg, wav, and anything else if ffmpeg is installed
    input: PathBuf,

    /// Where to create the project folder
    #[arg(short, long, value_name = "DIR", default_value = "melokopi-out")]
    output_dir: PathBuf,

    /// Language of the singing; improves note splitting where the model supports it and picks
    /// a fitting placeholder lyric
    #[arg(short, long, value_parser = LANGUAGES)]
    language: Option<String>,

    /// Size of the GAME note model
    #[arg(long, value_enum, default_value_t = ModelArg::Medium)]
    model: ModelArg,

    /// Tempo of the song, if the detected one is wrong (for example half or double)
    #[arg(long, value_parser = parse_bpm)]
    bpm: Option<f64>,

    /// Follow the beats with tempo changes (on), use one fixed tempo (off), or use one tempo
    /// unless the recording's tempo wanders (auto)
    #[arg(long, value_enum, default_value_t = TempoMapArg::Auto)]
    tempo_map: TempoMapArg,

    /// Snap notes to this note value, e.g. 16 for sixteenth notes [default: keep the singer's
    /// timing]
    #[arg(long, value_parser = parse_quantize, value_name = "4|8|16|32|64")]
    quantize: Option<u32>,

    /// Placeholder lyric put on every note [default: la, or ら for ja, 라 for ko]
    #[arg(long)]
    lyric: Option<String>,

    /// Shift every note, e.g. 12 or -12 to fit the voicebank's range
    #[arg(
        long,
        value_name = "SEMITONES",
        default_value_t = 0,
        allow_negative_numbers = true
    )]
    transpose: i32,

    /// The input is already a solo vocal; skip vocal separation
    #[arg(long)]
    no_separate: bool,

    /// Keep notes far quieter than the rest; normally they are dropped as accompaniment heard
    /// through the separated vocal
    #[arg(long)]
    keep_faint: bool,

    /// Also write the melody as a MIDI file
    #[arg(long)]
    midi: bool,

    /// Where to run the models
    #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
    device: DeviceArg,

    /// Sampling steps of the note model; more is slower and can be more accurate
    #[arg(long, value_name = "N", default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..))]
    steps: u32,

    /// Show how long each step took
    #[arg(short, long)]
    verbose: bool,

    /// Write what the models found to a JSON file, to compare implementations
    #[arg(long, value_name = "FILE", hide = true)]
    dump: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModelArg {
    Small,
    Medium,
    Large,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum TempoMapArg {
    Auto,
    On,
    Off,
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    Auto,
    Cuda,
    Cpu,
}

fn parse_bpm(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(bpm) if (20.0..=400.0).contains(&bpm) => Ok(bpm),
        _ => Err("must be a number between 20 and 400".into()),
    }
}

fn parse_quantize(text: &str) -> Result<u32, String> {
    match text.parse::<u32>() {
        Ok(value) if [4, 8, 16, 32, 64].contains(&value) => Ok(value),
        _ => Err("must be 4, 8, 16, 32 or 64".into()),
    }
}

impl Args {
    fn options(&self) -> Options {
        Options {
            output_dir: self.output_dir.clone(),
            language: self.language.clone(),
            model: match self.model {
                ModelArg::Small => NoteModel::Small,
                ModelArg::Medium => NoteModel::Medium,
                ModelArg::Large => NoteModel::Large,
            },
            bpm: self.bpm,
            tempo_map: match self.tempo_map {
                TempoMapArg::Auto => None,
                TempoMapArg::On => Some(true),
                TempoMapArg::Off => Some(false),
            },
            quantize: self.quantize,
            lyric: self.lyric.clone(),
            transpose: self.transpose,
            separate: !self.no_separate,
            keep_faint: self.keep_faint,
            midi: self.midi,
            device: match self.device {
                DeviceArg::Auto => Device::Auto,
                DeviceArg::Cuda => Device::Cuda,
                DeviceArg::Cpu => Device::Cpu,
            },
            steps: self.steps as usize,
            ..Options::new(&self.input)
        }
    }
}

/// Shows what the conversion is doing on the terminal.
struct Console {
    /// Whether progress can be shown in place.
    live: bool,
    verbose: bool,
    percent: Option<u32>,
    step_started: Instant,
    in_step: bool,
}

impl Console {
    fn new(verbose: bool) -> Self {
        let live = std::io::stderr().is_terminal();
        Self {
            live,
            verbose,
            percent: None,
            step_started: Instant::now(),
            in_step: false,
        }
    }

    /// Close the step that was running.
    fn finish(&mut self) {
        if self.percent.take().is_some() {
            eprint!("\r      \r");
        }
        if self.verbose && self.in_step {
            eprintln!("  took {:.1} s", self.step_started.elapsed().as_secs_f64());
        }
        self.in_step = false;
    }

    fn show(&mut self, event: Event) {
        match event {
            Event::Step(step) => {
                self.finish();
                eprintln!("[melokopi] {step}");
                if let Step::Downloading(spec) = step {
                    eprintln!("  The model files are licensed {}.", spec.license);
                }
                self.step_started = Instant::now();
                self.in_step = true;
            }
            Event::Progress(done) if self.live => {
                let percent = (done.clamp(0.0, 1.0) * 100.0) as u32;
                if self.percent != Some(percent) {
                    self.percent = Some(percent);
                    eprint!("\r  {percent:3}%");
                    let _ = std::io::stderr().flush();
                }
            }
            Event::Progress(_) => {}
        }
    }
}

fn summary(outcome: &Outcome) {
    let grid = &outcome.fit.grid;
    println!(
        "Wrote {}  ({:.0} s)",
        outcome.project.display(),
        outcome.seconds
    );
    let tones = outcome.notes.iter().map(|note| i32::from(note.tone));
    match (tones.clone().min(), tones.max()) {
        (Some(low), Some(high)) => println!(
            "  notes:  {}, from {} to {}",
            outcome.notes.len(),
            tone_name(low),
            tone_name(high)
        ),
        _ => println!("  notes:  none"),
    }
    if outcome.fit.follows_beats {
        let (slowest, fastest) = grid.bpm_range();
        println!(
            "  tempo:  {slowest:.1} to {fastest:.1} BPM, following the beats ({} tempo \
             changes), {}/4",
            grid.tempos().len(),
            grid.beats_per_bar()
        );
    } else {
        println!(
            "  tempo:  {} BPM, {}/4",
            pipeline::general(grid.bpm()),
            grid.beats_per_bar()
        );
    }
    println!(
        "  lyric:  every note says \"{}\" until you type the real words",
        outcome.lyric
    );
    for path in &outcome.files[1..] {
        println!("  also:   {}", path.display());
    }
    for warning in &outcome.warnings {
        println!("  note:   {warning}");
    }
    println!("Open the .ustx in OpenUtau, pick a singer for the Vocal track, then edit away.");
}

/// What the models found and what was made of it, for `tools/export/compare_runs.py`.
fn dump(outcome: &Outcome) -> serde_json::Value {
    let rows = |notes: &[melokopi_core::RawNote]| -> Vec<[f64; 3]> {
        notes.iter().map(|n| [n.start, n.end, n.pitch]).collect()
    };
    let (fit, grid) = (&outcome.fit, &outcome.fit.grid);
    serde_json::json!({
        "raw_notes": rows(&outcome.heard.raw_notes),
        "kept_notes": rows(&outcome.heard.notes),
        "beats": outcome.heard.beats,
        "downbeats": outcome.heard.downbeats,
        "grid": {
            "bpm": grid.bpm(),
            "origin": grid.origin(),
            "beats_per_bar": grid.beats_per_bar(),
            "changes": grid.changes(),
        },
        "fit": {
            "beat_count": fit.beat_count,
            "residual_ms": fit.residual_ms,
            "steady": fit.steady,
            "follows_beats": fit.follows_beats,
            "agreement": fit.agreement,
        },
        "tick_notes": outcome.notes.iter().map(|n| (n.position, n.duration, n.tone)).collect::<Vec<_>>(),
        "lyric": outcome.lyric,
        "warnings": outcome.warnings.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "seconds": outcome.seconds,
    })
}

fn main() -> ExitCode {
    let args = Args::parse();
    if args.bpm.is_some() && args.tempo_map == TempoMapArg::On {
        Args::command()
            .error(
                ErrorKind::ArgumentConflict,
                "--bpm sets one fixed tempo and cannot be combined with --tempo-map on",
            )
            .exit();
    }

    // The first Ctrl-C asks the conversion to stop and tidy up; the second one ends it at once.
    let interrupted = Arc::new(AtomicBool::new(false));
    let flag = interrupted.clone();
    let _ = ctrlc::set_handler(move || {
        if flag.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
    });

    let mut console = Console::new(args.verbose);
    if args.verbose {
        eprintln!(
            "[melokopi] Models are kept in {}",
            models::cache_dir().display()
        );
    }
    let result = pipeline::run(&args.options(), &mut |event| {
        if interrupted.load(Ordering::SeqCst) {
            return Err(Cancelled);
        }
        console.show(event);
        Ok(())
    });
    console.finish();

    let outcome = match result {
        Ok(outcome) => outcome,
        Err(pipeline::Error::Cancelled) => {
            eprintln!("Interrupted.");
            return ExitCode::from(130);
        }
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };
    summary(&outcome);
    if let Some(path) = &args.dump
        && let Err(error) = std::fs::write(path, dump(&outcome).to_string())
    {
        eprintln!("error: Could not write {}: {error}", path.display());
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
