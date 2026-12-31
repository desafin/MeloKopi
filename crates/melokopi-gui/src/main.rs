//! The MeloKopi window: drop a song, press Convert, get an OpenUtau project.

// On Windows, do not open a console window next to the program's own.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod text;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use eframe::egui;
use melokopi::models::{self, NoteModel};
use melokopi::pipeline::{self, Event, Options, Outcome, Step, default_lyric};
use melokopi::progress::Cancelled;
use melokopi_core::timeline::tone_name;
use text::{Lang, QUANTIZE, SONG_LANGUAGES, Tempo};

/// File name endings offered by the file dialog. Other files can still be chosen.
const AUDIO_EXTENSIONS: [&str; 14] = [
    "mp3", "m4a", "aac", "flac", "ogg", "oga", "opus", "wav", "aif", "aiff", "wma", "mp4", "mkv",
    "webm",
];

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("MeloKopi")
            .with_app_id("melokopi")
            .with_inner_size([700.0, 780.0])
            .with_min_inner_size([480.0, 420.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "MeloKopi",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}

/// What the conversion thread tells the window.
enum Message {
    Event(Event),
    Done(Box<Result<Outcome, pipeline::Error>>),
}

/// A conversion that is running.
struct Job {
    messages: Receiver<Message>,
    cancel: Arc<AtomicBool>,
    /// The steps so far; the last one is under way.
    steps: Vec<Step>,
    /// The share of the current step that is done.
    progress: f32,
    started: Instant,
}

/// How the last conversion ended.
enum Ended {
    Finished(Box<Outcome>),
    /// With what went wrong, or without if the conversion broke off and could not say. Kept
    /// as it is, so that it is told in the language the window has now.
    Failed(Option<pipeline::Error>),
    Cancelled,
}

struct App {
    lang: Lang,
    input: Option<PathBuf>,
    /// Where the project folder is created. Next to the song when `None`.
    output_dir: Option<PathBuf>,
    song_language: Option<&'static str>,
    solo_vocal: bool,
    midi: bool,
    model: NoteModel,
    tempo: Tempo,
    bpm: f64,
    quantize: Option<u32>,
    lyric: String,
    transpose: i32,
    keep_faint: bool,
    steps: usize,
    job: Option<Job>,
    ended: Option<Ended>,
    /// Scroll to the progress or the result: set when a conversion starts and when it ends.
    reveal: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.global_style_mut(|style| {
            use egui::{FontId, TextStyle};
            style
                .text_styles
                .insert(TextStyle::Body, FontId::proportional(15.0));
            style
                .text_styles
                .insert(TextStyle::Button, FontId::proportional(15.0));
            style
                .text_styles
                .insert(TextStyle::Heading, FontId::proportional(24.0));
            style
                .text_styles
                .insert(TextStyle::Small, FontId::proportional(12.5));
            style.spacing.item_spacing = egui::vec2(8.0, 8.0);
            style.spacing.button_padding = egui::vec2(10.0, 5.0);
            style.spacing.interact_size.y = 26.0;
        });

        let saved = |key: &str| cc.storage.and_then(|storage| storage.get_string(key));
        let song_language = saved("song_language").and_then(|code| {
            SONG_LANGUAGES
                .into_iter()
                .flatten()
                .find(|known| *known == code)
        });
        let app = Self {
            lang: saved("language")
                .and_then(|c| Lang::from_code(&c))
                .unwrap_or_else(Lang::of_system),
            input: None,
            output_dir: remembered_folder(saved(SAVE_FOLDER)),
            song_language,
            solo_vocal: false,
            midi: saved("midi").is_some_and(|value| value == "true"),
            model: saved("model")
                .and_then(|name| name.parse().ok())
                .unwrap_or_default(),
            tempo: Tempo::Auto,
            bpm: 120.0,
            quantize: None,
            lyric: String::new(),
            transpose: 0,
            keep_faint: false,
            steps: 8,
            job: None,
            ended: None,
            reveal: false,
        };
        app.with_song_from_command_line()
    }

    /// Start with the song named on the command line, as "Open with" in a file manager does.
    fn with_song_from_command_line(mut self) -> Self {
        if let Some(path) = std::env::args_os().nth(1).map(PathBuf::from) {
            // The file manager's folder is not the program's, so remember the whole path.
            self.input = Some(std::path::absolute(&path).unwrap_or(path));
        }
        self
    }

    /// The folder the project folder is created in.
    fn output_dir(&self) -> Option<PathBuf> {
        match (&self.output_dir, &self.input) {
            (Some(folder), _) => Some(folder.clone()),
            (None, Some(input)) => Some(
                input
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join("melokopi-out"),
            ),
            (None, None) => None,
        }
    }

    fn options(&self) -> Option<Options> {
        let input = self.input.clone()?;
        Some(Options {
            output_dir: self.output_dir()?,
            language: self.song_language.map(String::from),
            model: self.model,
            bpm: (self.tempo == Tempo::Manual).then_some(self.bpm),
            tempo_map: match self.tempo {
                Tempo::Auto => None,
                Tempo::Follow => Some(true),
                Tempo::Fixed | Tempo::Manual => Some(false),
            },
            quantize: self.quantize,
            lyric: Some(self.lyric.trim().to_string()).filter(|lyric| !lyric.is_empty()),
            transpose: self.transpose,
            separate: !self.solo_vocal,
            keep_faint: self.keep_faint,
            midi: self.midi,
            steps: self.steps,
            ..Options::new(input)
        })
    }

    /// Megabytes of models the next conversion has to download first.
    fn to_download(&self) -> u32 {
        let mut needed = vec![self.model.spec(), &models::BEATS];
        if !self.solo_vocal {
            needed.push(&models::SEPARATION);
        }
        needed
            .into_iter()
            .filter(|spec| !models::is_cached(spec))
            .map(|spec| spec.size_mb)
            .sum()
    }

    fn choose_file(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .add_filter(self.lang.audio_files(), &AUDIO_EXTENSIONS)
            .add_filter(self.lang.all_files(), &["*"]);
        if let Some(folder) = self.input.as_deref().and_then(Path::parent) {
            dialog = dialog.set_directory(folder);
        }
        if let Some(path) = dialog.pick_file() {
            self.set_input(path);
        }
    }

    fn set_input(&mut self, path: PathBuf) {
        self.input = Some(path);
        self.ended = None;
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(options) = self.options() else {
            return;
        };
        let (sender, messages) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let (stop, ctx) = (cancel.clone(), ctx.clone());
        std::thread::spawn(move || {
            let result = pipeline::run(&options, &mut |event| {
                if stop.load(Ordering::Relaxed) {
                    return Err(Cancelled);
                }
                let _ = sender.send(Message::Event(event));
                ctx.request_repaint();
                Ok(())
            });
            let _ = sender.send(Message::Done(Box::new(result)));
            ctx.request_repaint();
        });
        self.ended = None;
        self.reveal = true;
        self.job = Some(Job {
            messages,
            cancel,
            steps: Vec::new(),
            progress: 0.0,
            started: Instant::now(),
        });
    }

    /// Take in what the conversion thread has sent.
    fn receive(&mut self) {
        let Some(job) = &mut self.job else { return };
        loop {
            match job.messages.try_recv() {
                Ok(Message::Event(Event::Step(step))) => {
                    job.steps.push(step);
                    job.progress = 0.0;
                    self.reveal = true;
                }
                Ok(Message::Event(Event::Progress(done))) => job.progress = done,
                Ok(Message::Done(result)) => {
                    self.ended = Some(match *result {
                        Ok(outcome) => Ended::Finished(Box::new(outcome)),
                        Err(pipeline::Error::Cancelled) => Ended::Cancelled,
                        Err(error) => Ended::Failed(Some(error)),
                    });
                    self.job = None;
                    self.reveal = true;
                    return;
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.ended = Some(Ended::Failed(None));
                    self.job = None;
                    self.reveal = true;
                    return;
                }
            }
        }
    }

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.heading("MeloKopi");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.selectable_value(&mut self.lang, Lang::En, "English");
                ui.selectable_value(&mut self.lang, Lang::Ko, "한국어");
            });
        });
        ui.label(egui::RichText::new(self.lang.tagline()).weak());
        ui.add_space(4.0);
    }

    /// The place to drop a song, and the song that was chosen.
    fn song(&mut self, ui: &mut egui::Ui) {
        let running = self.job.is_some();
        let hovering = !running && ui.input(|input| !input.raw.hovered_files.is_empty());
        let mut frame = egui::Frame::group(ui.style())
            .inner_margin(18.0)
            .corner_radius(8.0);
        if hovering {
            frame = frame
                .stroke(egui::Stroke::new(2.0, ui.visuals().selection.bg_fill))
                .fill(ui.visuals().faint_bg_color);
        }
        frame.show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| match self.input.clone() {
                None => {
                    let title = if hovering {
                        self.lang.drop_now()
                    } else {
                        self.lang.drop_here()
                    };
                    ui.label(egui::RichText::new(title).size(19.0).strong());
                    ui.label(egui::RichText::new(self.lang.formats()).weak());
                    if ui.button(self.lang.choose_file()).clicked() {
                        self.choose_file();
                    }
                }
                Some(path) => {
                    let name = path
                        .file_name()
                        .unwrap_or(path.as_os_str())
                        .to_string_lossy();
                    ui.label(egui::RichText::new(format!("♪ {name}")).size(19.0).strong());
                    if let Some(folder) = path.parent() {
                        ui.label(egui::RichText::new(folder.display().to_string()).weak());
                    }
                    let another = egui::Button::new(self.lang.another_file());
                    if ui.add_enabled(!running, another).clicked() {
                        self.choose_file();
                    }
                }
            });
        });
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        egui::Grid::new("settings")
            .num_columns(2)
            .spacing([16.0, 10.0])
            .show(ui, |ui| {
                ui.label(lang.song_language());
                egui::ComboBox::from_id_salt("song language")
                    .width(200.0)
                    .selected_text(lang.song_language_name(self.song_language))
                    .show_ui(ui, |ui| {
                        for code in SONG_LANGUAGES {
                            ui.selectable_value(
                                &mut self.song_language,
                                code,
                                lang.song_language_name(code),
                            );
                        }
                    })
                    .response
                    .on_hover_text(lang.song_language_hint());
                ui.end_row();

                ui.label(lang.save_to());
                ui.horizontal(|ui| {
                    if ui.button(lang.change()).clicked() {
                        let mut dialog = rfd::FileDialog::new();
                        if let Some(folder) = self.output_dir().filter(|folder| folder.is_dir()) {
                            dialog = dialog.set_directory(folder);
                        }
                        if let Some(folder) = dialog.pick_folder() {
                            self.output_dir = Some(folder);
                        }
                    }
                    if self.output_dir.is_some() && ui.button(lang.next_to_song()).clicked() {
                        self.output_dir = None;
                    }
                    let folder = match self.output_dir() {
                        Some(folder) => folder.display().to_string(),
                        None => lang.save_to_placeholder().to_string(),
                    };
                    ui.add(egui::Label::new(egui::RichText::new(folder).weak()).truncate());
                });
                ui.end_row();

                ui.label("");
                ui.vertical(|ui| {
                    ui.checkbox(&mut self.solo_vocal, lang.solo_vocal());
                    ui.checkbox(&mut self.midi, lang.also_midi());
                });
                ui.end_row();
            });

        egui::CollapsingHeader::new(lang.advanced()).show(ui, |ui| {
            egui::Grid::new("advanced")
                .num_columns(2)
                .spacing([16.0, 10.0])
                .show(ui, |ui| {
                    ui.label(lang.note_model());
                    egui::ComboBox::from_id_salt("note model")
                        .width(220.0)
                        .selected_text(lang.note_model_name(self.model))
                        .show_ui(ui, |ui| {
                            for model in NoteModel::ALL {
                                ui.selectable_value(
                                    &mut self.model,
                                    model,
                                    lang.note_model_name(model),
                                );
                            }
                        });
                    ui.end_row();

                    ui.label(lang.tempo());
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("tempo")
                            .width(220.0)
                            .selected_text(lang.tempo_name(self.tempo))
                            .show_ui(ui, |ui| {
                                for tempo in Tempo::ALL {
                                    ui.selectable_value(
                                        &mut self.tempo,
                                        tempo,
                                        lang.tempo_name(tempo),
                                    );
                                }
                            });
                        if self.tempo == Tempo::Manual {
                            let bpm = egui::DragValue::new(&mut self.bpm)
                                .range(20.0..=400.0)
                                .speed(0.5)
                                .max_decimals(2)
                                .suffix(" BPM");
                            ui.add(bpm);
                        }
                    });
                    ui.end_row();

                    ui.label(lang.quantize());
                    egui::ComboBox::from_id_salt("quantize")
                        .width(220.0)
                        .selected_text(lang.quantize_name(self.quantize))
                        .show_ui(ui, |ui| {
                            for value in QUANTIZE {
                                ui.selectable_value(
                                    &mut self.quantize,
                                    value,
                                    lang.quantize_name(value),
                                );
                            }
                        });
                    ui.end_row();

                    ui.label(lang.lyric());
                    let lyric = egui::TextEdit::singleline(&mut self.lyric)
                        .hint_text(default_lyric(self.song_language))
                        .desired_width(100.0);
                    ui.add(lyric);
                    ui.end_row();

                    ui.label(lang.transpose());
                    let transpose = egui::DragValue::new(&mut self.transpose)
                        .range(-36..=36)
                        .suffix(lang.semitones());
                    ui.add(transpose);
                    ui.end_row();

                    ui.label(lang.steps());
                    ui.add(egui::DragValue::new(&mut self.steps).range(1..=64))
                        .on_hover_text(lang.steps_hint());
                    ui.end_row();

                    ui.label("");
                    ui.checkbox(&mut self.keep_faint, lang.keep_faint());
                    ui.end_row();
                });
        });
    }

    /// The Convert button, or the conversion under way.
    fn action(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        let Some(job) = &self.job else {
            let megabytes = self.to_download();
            let button = egui::Button::new(egui::RichText::new(lang.convert()).size(18.0).strong());
            let size = [ui.available_width(), 44.0];
            let clicked = ui
                .add_enabled_ui(self.input.is_some(), |ui| {
                    ui.add_sized(size, button).clicked()
                })
                .inner;
            if clicked {
                self.start(ui.ctx());
            }
            if megabytes > 0 {
                ui.label(
                    egui::RichText::new(lang.download_notice(megabytes))
                        .small()
                        .weak(),
                );
            }
            return;
        };

        let cancelling = job.cancel.load(Ordering::Relaxed);
        let frame = egui::Frame::group(ui.style())
            .inner_margin(14.0)
            .corner_radius(8.0);
        let shown = frame.show(ui, |ui| {
            ui.set_width(ui.available_width());
            let (current, finished) = match job.steps.split_last() {
                Some((current, finished)) => (Some(current), finished),
                None => (None, &[][..]),
            };
            for step in finished {
                ui.label(egui::RichText::new(format!("✔ {}", lang.step(step))).weak());
            }
            if let Some(step) = current {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(egui::RichText::new(lang.step(step)).strong());
                });
                let bar = egui::ProgressBar::new(job.progress).show_percentage();
                ui.add(bar);
            }
            ui.horizontal(|ui| {
                let label = if cancelling {
                    lang.cancelling()
                } else {
                    lang.cancel()
                };
                if ui
                    .add_enabled(!cancelling, egui::Button::new(label))
                    .clicked()
                {
                    job.cancel.store(true, Ordering::Relaxed);
                }
                ui.label(egui::RichText::new(lang.elapsed(job.started.elapsed().as_secs())).weak());
            });
        });
        if self.reveal {
            shown.response.scroll_to_me(Some(egui::Align::BOTTOM));
        }
        // Keep the clock ticking.
        ui.ctx().request_repaint_after(Duration::from_millis(500));
    }

    /// How the last conversion ended.
    fn report(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        let Some(ended) = &self.ended else { return };
        let frame = egui::Frame::group(ui.style())
            .inner_margin(14.0)
            .corner_radius(8.0);
        let shown = frame.show(ui, |ui| {
            ui.set_width(ui.available_width());
            match ended {
                Ended::Cancelled => {
                    ui.label(lang.cancelled());
                }
                Ended::Failed(reason) => {
                    let title = egui::RichText::new(lang.failed()).size(18.0).strong();
                    ui.label(title.color(ui.visuals().error_fg_color));
                    ui.label(match reason {
                        Some(error) => lang.error(error),
                        None => lang.crashed().into(),
                    });
                }
                Ended::Finished(outcome) => {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(lang.done()).size(18.0).strong());
                        ui.label(egui::RichText::new(lang.took(outcome.seconds)).weak());
                    });
                    let tones = outcome.notes.iter().map(|note| i32::from(note.tone));
                    let range = tones.clone().min().zip(tones.max());
                    let range = range.map(|(low, high)| (tone_name(low), tone_name(high)));
                    ui.label(format!("• {}", lang.notes(outcome.notes.len(), range)));
                    let (fit, grid) = (&outcome.fit, &outcome.fit.grid);
                    let tempo = if fit.follows_beats {
                        let (slowest, fastest) = grid.bpm_range();
                        let changes = grid.tempos().len();
                        lang.tempo_map(slowest, fastest, changes, grid.beats_per_bar())
                    } else {
                        lang.fixed_tempo(grid.bpm(), grid.beats_per_bar())
                    };
                    ui.label(format!("• {tempo}"));
                    ui.label(format!("• {}", lang.lyric_note(&outcome.lyric)));
                    for warning in &outcome.warnings {
                        let text = egui::RichText::new(format!("⚠ {}", lang.warning(warning)));
                        ui.label(text.color(ui.visuals().warn_fg_color));
                    }
                    ui.separator();
                    for file in &outcome.files {
                        let name = file
                            .file_name()
                            .unwrap_or(file.as_os_str())
                            .to_string_lossy();
                        ui.label(egui::RichText::new(name).monospace());
                    }
                    ui.horizontal(|ui| {
                        if ui.button(lang.open_folder()).clicked()
                            && let Some(folder) = outcome.project.parent()
                        {
                            open_folder(folder);
                        }
                        let folder = outcome.project.parent().unwrap_or(Path::new(""));
                        let folder = egui::RichText::new(folder.display().to_string()).weak();
                        ui.add(egui::Label::new(folder).truncate());
                    });
                    ui.label(egui::RichText::new(lang.what_next()).weak());
                }
            }
        });
        if self.reveal {
            shown.response.scroll_to_me(Some(egui::Align::BOTTOM));
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.receive();
        if self.job.is_none() {
            let dropped = ui.input(|input| {
                input
                    .raw
                    .dropped_files
                    .first()
                    .map(|file| file.path().to_path_buf())
            });
            if let Some(path) = dropped {
                self.set_input(path);
            }
        }

        egui::Panel::top("header").show(ui, |ui| self.header(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| {
                    // Leave room for the scroll bar, which floats over the right edge.
                    let room = egui::Margin {
                        right: 10,
                        ..egui::Margin::ZERO
                    };
                    egui::Frame::NONE.inner_margin(room).show(ui, |ui| {
                        ui.add_space(4.0);
                        self.song(ui);
                        ui.add_space(4.0);
                        ui.add_enabled_ui(self.job.is_none(), |ui| self.settings(ui));
                        ui.add_space(4.0);
                        self.action(ui);
                        self.report(ui);
                        ui.add_space(8.0);
                    });
                });
        });
        self.reveal = false;
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string("language", self.lang.code().into());
        storage.set_string(
            "song_language",
            self.song_language.unwrap_or_default().into(),
        );
        storage.set_string("midi", self.midi.to_string());
        storage.set_string("model", self.model.name().into());
        storage.set_string(SAVE_FOLDER, folder_to_remember(self.output_dir.as_deref()));
    }
}

/// The name the chosen folder is remembered under between sessions.
const SAVE_FOLDER: &str = "output_dir";

/// What is written down of the chosen folder: its path, or nothing for "next to the song".
fn folder_to_remember(chosen: Option<&Path>) -> String {
    chosen.and_then(Path::to_str).unwrap_or_default().into()
}

/// The folder chosen in an earlier session, if it is still there. A folder that is gone,
/// such as one on a drive that is not plugged in, is forgotten, and the projects go next to
/// the song again.
fn remembered_folder(saved: Option<String>) -> Option<PathBuf> {
    saved
        .filter(|folder| !folder.is_empty())
        .map(PathBuf::from)
        .filter(|folder| folder.is_dir())
}

/// Show a folder in the system's file manager.
fn open_folder(folder: &Path) {
    let program = if cfg!(target_os = "windows") {
        "explorer"
    } else {
        "xdg-open"
    };
    let _ = std::process::Command::new(program).arg(folder).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_that_is_still_there_is_remembered() {
        let folder = std::env::temp_dir();
        let saved = folder_to_remember(Some(&folder));
        assert_eq!(remembered_folder(Some(saved)), Some(folder));
    }

    #[test]
    fn a_folder_that_is_gone_is_forgotten() {
        let gone = std::env::temp_dir().join("melokopi-no-such-folder-7f3a");
        assert!(!gone.exists());
        assert_eq!(
            remembered_folder(Some(folder_to_remember(Some(&gone)))),
            None
        );
    }

    #[test]
    fn nothing_saved_means_next_to_the_song() {
        assert_eq!(remembered_folder(None), None);
        assert_eq!(remembered_folder(Some(folder_to_remember(None))), None);
    }

    #[test]
    fn a_file_is_not_a_folder_to_save_to() {
        let file = std::env::current_exe().unwrap();
        assert_eq!(
            remembered_folder(Some(folder_to_remember(Some(&file)))),
            None
        );
    }
}
