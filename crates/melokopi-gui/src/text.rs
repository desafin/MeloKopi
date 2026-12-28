//! Everything the window says, in Korean and in English.

use melokopi::audio::{AudioError, Remedy};
use melokopi::models::{ModelSpec, NoteModel};
use melokopi::pipeline::{self, Step, Warning, general};
use melokopi::runtime::ModelError;
use melokopi_core::timeline::GridError;

/// The language of the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Ko,
    En,
}

/// A choice of tempo handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tempo {
    Auto,
    Follow,
    Fixed,
    Manual,
}

impl Tempo {
    pub const ALL: [Tempo; 4] = [Tempo::Auto, Tempo::Follow, Tempo::Fixed, Tempo::Manual];
}

/// The languages a song can be in: the code MeloKopi knows it by, and its name.
pub const SONG_LANGUAGES: [Option<&str>; 6] = [
    None,
    Some("ja"),
    Some("en"),
    Some("ko"),
    Some("zh"),
    Some("yue"),
];

/// The note values notes can be snapped to.
pub const QUANTIZE: [Option<u32>; 6] = [None, Some(4), Some(8), Some(16), Some(32), Some(64)];

impl Lang {
    /// The language of the system, if it is one the window speaks; English otherwise.
    pub fn of_system() -> Self {
        match sys_locale::get_locale() {
            Some(locale) if locale.to_lowercase().starts_with("ko") => Lang::Ko,
            _ => Lang::En,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Lang::Ko => "ko",
            Lang::En => "en",
        }
    }

    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "ko" => Some(Lang::Ko),
            "en" => Some(Lang::En),
            _ => None,
        }
    }

    fn pick(self, ko: &'static str, en: &'static str) -> &'static str {
        match self {
            Lang::Ko => ko,
            Lang::En => en,
        }
    }

    pub fn tagline(self) -> &'static str {
        self.pick(
            "노래의 보컬 멜로디를 OpenUtau 프로젝트로 바꿔요",
            "Turn the vocal melody of a song into an OpenUtau project",
        )
    }

    pub fn drop_here(self) -> &'static str {
        self.pick(
            "노래 파일을 여기에 끌어다 놓으세요",
            "Drop a song file here",
        )
    }

    pub fn drop_now(self) -> &'static str {
        self.pick("여기에 놓으세요", "Drop it here")
    }

    pub fn formats(self) -> &'static str {
        self.pick(
            "mp3 · m4a · flac · ogg · wav (ffmpeg가 있으면 다른 형식도 돼요)",
            "mp3 · m4a · flac · ogg · wav (and other formats if ffmpeg is installed)",
        )
    }

    pub fn choose_file(self) -> &'static str {
        self.pick("파일 선택…", "Choose a file…")
    }

    pub fn another_file(self) -> &'static str {
        self.pick("다른 파일…", "Another file…")
    }

    pub fn audio_files(self) -> &'static str {
        self.pick("오디오 파일", "Audio files")
    }

    pub fn all_files(self) -> &'static str {
        self.pick("모든 파일", "All files")
    }

    pub fn song_language(self) -> &'static str {
        self.pick("노래 언어", "Language of the song")
    }

    pub fn song_language_name(self, code: Option<&str>) -> &'static str {
        match code {
            Some("ja") => self.pick("일본어", "Japanese"),
            Some("en") => self.pick("영어", "English"),
            Some("ko") => self.pick("한국어", "Korean"),
            Some("zh") => self.pick("중국어 (표준어)", "Chinese (Mandarin)"),
            Some("yue") => self.pick("광둥어", "Cantonese"),
            _ => self.pick("지정 안 함", "Not set"),
        }
    }

    pub fn song_language_hint(self) -> &'static str {
        self.pick(
            "언어를 고르면 음표를 더 잘 나누고, 그 언어에 맞는 임시 가사를 넣어요.",
            "Naming the language improves note splitting and picks a fitting placeholder lyric.",
        )
    }

    pub fn save_to(self) -> &'static str {
        self.pick("저장 위치", "Save to")
    }

    pub fn change(self) -> &'static str {
        self.pick("변경…", "Change…")
    }

    pub fn next_to_song(self) -> &'static str {
        self.pick("노래 옆에 저장", "Next to the song")
    }

    pub fn save_to_placeholder(self) -> &'static str {
        self.pick(
            "노래 파일 옆의 melokopi-out 폴더",
            "The melokopi-out folder next to the song",
        )
    }

    pub fn solo_vocal(self) -> &'static str {
        self.pick(
            "보컬만 있는 파일이에요 (보컬 분리 건너뛰기)",
            "This file is a solo vocal (skip vocal separation)",
        )
    }

    pub fn also_midi(self) -> &'static str {
        self.pick("MIDI 파일도 저장", "Also save a MIDI file")
    }

    pub fn advanced(self) -> &'static str {
        self.pick("고급 설정", "Advanced")
    }

    pub fn note_model(self) -> &'static str {
        self.pick("음표 모델", "Note model")
    }

    pub fn note_model_name(self, model: NoteModel) -> &'static str {
        match model {
            NoteModel::Small => self.pick("작은 모델 (빠름)", "Small (fast)"),
            NoteModel::Medium => self.pick("보통 모델", "Medium"),
            NoteModel::Large => self.pick("큰 모델 (더 정확, 느림)", "Large (more accurate, slow)"),
        }
    }

    pub fn tempo(self) -> &'static str {
        self.pick("템포", "Tempo")
    }

    pub fn tempo_name(self, tempo: Tempo) -> &'static str {
        match tempo {
            Tempo::Auto => self.pick("자동", "Automatic"),
            Tempo::Follow => {
                self.pick("박자를 따라가는 템포맵", "Tempo map that follows the beats")
            }
            Tempo::Fixed => self.pick("한 가지 템포로 고정", "One fixed tempo"),
            Tempo::Manual => self.pick("BPM 직접 지정", "Set the BPM"),
        }
    }

    pub fn quantize(self) -> &'static str {
        self.pick("음표 맞춤 (퀀타이즈)", "Snap notes (quantize)")
    }

    pub fn quantize_name(self, value: Option<u32>) -> String {
        match (self, value) {
            (Lang::Ko, None) => "안 함 (부른 타이밍 그대로)".into(),
            (Lang::En, None) => "Off (keep the singer's timing)".into(),
            (Lang::Ko, Some(value)) => format!("{value}분음표"),
            (Lang::En, Some(value)) => format!("1/{value} notes"),
        }
    }

    pub fn lyric(self) -> &'static str {
        self.pick("임시 가사", "Placeholder lyric")
    }

    pub fn transpose(self) -> &'static str {
        self.pick("조옮김", "Transpose")
    }

    pub fn semitones(self) -> &'static str {
        self.pick(" 반음", " semitones")
    }

    pub fn keep_faint(self) -> &'static str {
        self.pick("아주 작은 음표도 유지", "Keep very faint notes")
    }

    pub fn steps(self) -> &'static str {
        self.pick("음표 모델 반복 횟수", "Note model steps")
    }

    pub fn steps_hint(self) -> &'static str {
        self.pick(
            "많을수록 느리지만 더 정확할 수 있어요.",
            "More is slower and can be more accurate.",
        )
    }

    pub fn convert(self) -> &'static str {
        self.pick("변환 시작", "Convert")
    }

    pub fn cancel(self) -> &'static str {
        self.pick("취소", "Cancel")
    }

    pub fn cancelling(self) -> &'static str {
        self.pick("취소하는 중…", "Cancelling…")
    }

    pub fn cancelled(self) -> &'static str {
        self.pick("변환을 취소했어요.", "The conversion was cancelled.")
    }

    /// What the first conversion has to download.
    pub fn download_notice(self, megabytes: u32) -> String {
        match self {
            Lang::Ko => format!(
                "처음 변환할 때 모델 약 {megabytes} MB를 내려받아요. 일부 모델은 비상업적 \
                 용도로만 쓸 수 있어요."
            ),
            Lang::En => format!(
                "The first conversion downloads about {megabytes} MB of models. Some of them \
                 are licensed for non-commercial use only."
            ),
        }
    }

    fn model_title(self, spec: &ModelSpec) -> String {
        match self {
            Lang::En => spec.title.to_string(),
            Lang::Ko if spec.name.starts_with("game-") => {
                let size = spec.name.rsplit('-').next().unwrap_or_default();
                format!("음표 모델 (GAME {size})")
            }
            Lang::Ko if spec.name.starts_with("htdemucs") => "보컬 분리 모델 (Demucs)".into(),
            Lang::Ko => "박자 추적 모델 (Beat This!)".into(),
        }
    }

    pub fn step(self, step: &Step) -> String {
        match (self, step) {
            (Lang::En, Step::Downloading(spec)) => {
                format!("Downloading {} ({} MB)", spec.title, spec.size_mb)
            }
            (Lang::En, Step::Transcribing { model, .. }) => {
                format!("Transcribing notes (GAME {})", model.name())
            }
            (Lang::En, step) => step.to_string(),
            (Lang::Ko, Step::Reading { file }) => format!("{file} 읽는 중"),
            (Lang::Ko, Step::Downloading(spec)) => {
                format!(
                    "{} 내려받는 중 ({} MB)",
                    self.model_title(spec),
                    spec.size_mb
                )
            }
            (Lang::Ko, Step::Separating) => "보컬과 반주를 분리하는 중 (Demucs)".into(),
            (Lang::Ko, Step::Transcribing { model, .. }) => {
                format!("음표를 받아 적는 중 (GAME {})", model.name())
            }
            (Lang::Ko, Step::FindingTempo) => "템포를 찾는 중 (Beat This!)".into(),
            (Lang::Ko, Step::Writing) => "프로젝트를 저장하는 중".into(),
        }
    }

    pub fn elapsed(self, seconds: u64) -> String {
        let (minutes, seconds) = (seconds / 60, seconds % 60);
        match self {
            Lang::Ko => format!("{minutes}:{seconds:02} 지남"),
            Lang::En => format!("{minutes}:{seconds:02} elapsed"),
        }
    }

    pub fn done(self) -> &'static str {
        self.pick("완성했어요!", "Done!")
    }

    pub fn took(self, seconds: f64) -> String {
        match self {
            Lang::Ko => format!("{seconds:.0}초 걸렸어요"),
            Lang::En => format!("took {seconds:.0} s"),
        }
    }

    pub fn notes(self, count: usize, range: Option<(String, String)>) -> String {
        match (self, range) {
            (Lang::Ko, Some((low, high))) => format!("음표 {count}개 ({low} ~ {high})"),
            (Lang::En, Some((low, high))) => format!("{count} notes, from {low} to {high}"),
            (Lang::Ko, None) => "음표 없음".into(),
            (Lang::En, None) => "No notes".into(),
        }
    }

    pub fn fixed_tempo(self, bpm: f64, beats_per_bar: u32) -> String {
        match self {
            Lang::Ko => format!("템포 {} BPM, {beats_per_bar}/4박자", general(bpm)),
            Lang::En => format!("Tempo {} BPM, {beats_per_bar}/4", general(bpm)),
        }
    }

    pub fn tempo_map(
        self,
        slowest: f64,
        fastest: f64,
        changes: usize,
        beats_per_bar: u32,
    ) -> String {
        match self {
            Lang::Ko => format!(
                "템포 {slowest:.1} ~ {fastest:.1} BPM (박자를 따라가는 템포맵, 템포 변화 \
                 {changes}번), {beats_per_bar}/4박자"
            ),
            Lang::En => format!(
                "Tempo {slowest:.1} to {fastest:.1} BPM, following the beats ({changes} tempo \
                 changes), {beats_per_bar}/4"
            ),
        }
    }

    pub fn lyric_note(self, lyric: &str) -> String {
        match self {
            Lang::Ko => {
                format!("모든 음표의 가사는 \"{lyric}\"예요. OpenUtau에서 진짜 가사로 바꾸세요.")
            }
            Lang::En => {
                format!("Every note says \"{lyric}\" until you type the real words in OpenUtau.")
            }
        }
    }

    pub fn open_folder(self) -> &'static str {
        self.pick("폴더 열기", "Open the folder")
    }

    pub fn what_next(self) -> &'static str {
        self.pick(
            "OpenUtau에서 .ustx 파일을 열고, Vocal 트랙의 가수를 고른 다음 편집하세요.",
            "Open the .ustx in OpenUtau, pick a singer for the Vocal track, then edit away.",
        )
    }

    pub fn failed(self) -> &'static str {
        self.pick("변환하지 못했어요", "The conversion failed")
    }

    pub fn crashed(self) -> &'static str {
        self.pick(
            "프로그램 안에서 예상하지 못한 오류가 났어요.",
            "MeloKopi ran into an unexpected error.",
        )
    }

    /// What went wrong. What the system or a library says about it stays as they say it.
    pub fn error(self, error: &pipeline::Error) -> String {
        let Lang::Ko = self else {
            return error.to_string();
        };
        match error {
            pipeline::Error::Audio(error) => match error {
                AudioError::NotFound(path) => {
                    format!("파일을 찾을 수 없어요: {}", path.display())
                }
                AudioError::Unreadable { name, reason, hint } => format!(
                    "{name} 파일을 오디오로 읽지 못했어요: {reason}. {}",
                    match hint {
                        Remedy::Ffmpeg => "ffmpeg를 설치하면 더 많은 형식을 읽을 수 있어요.",
                        Remedy::FfmpegOrStereo =>
                            "ffmpeg를 설치하거나, 먼저 스테레오로 변환해 보세요.",
                    }
                ),
                AudioError::Empty(name) => format!("{name} 파일에 소리가 들어 있지 않아요."),
                AudioError::Ffmpeg { name, detail } => {
                    format!("ffmpeg가 {name} 파일을 읽지 못했어요: {detail}")
                }
                AudioError::Write { path, reason } => {
                    format!("{} 파일을 저장하지 못했어요: {reason}", path.display())
                }
            },
            pipeline::Error::Model(error) => match error {
                ModelError::Download { url, reason } => format!(
                    "모델을 내려받지 못했어요. 인터넷 연결을 확인하고 다시 시도해 보세요.\n\
                     {url}: {reason}"
                ),
                ModelError::Checksum { url } => format!(
                    "내려받은 모델 파일이 기대한 것과 달라서 버렸어요. 다시 시도해 보세요. \
                     계속 실패하면 공개된 파일이 바뀌었을 수 있어요.\n{url}"
                ),
                ModelError::Archive(detail) => {
                    format!("내려받은 모델 파일을 쓸 수 없어요.\n{detail}")
                }
                ModelError::Unreadable { path, reason } => {
                    format!("{path} 파일을 읽지 못했어요: {reason}")
                }
                ModelError::Write { path, reason } => {
                    format!("{path} 파일을 저장하지 못했어요: {reason}")
                }
                ModelError::Load { what, reason } => {
                    format!("모델 파일({what})을 불러오지 못했어요: {reason}")
                }
                ModelError::Run { what, reason } => {
                    format!("모델({what})을 실행하지 못했어요: {reason}")
                }
                ModelError::Unsupported(detail) => {
                    format!("이 프로그램이 지원하지 않는 설정이에요.\n{detail}")
                }
                ModelError::Cancelled => self.cancelled().into(),
            },
            pipeline::Error::Grid(error) => format!(
                "템포 격자를 만들지 못했어요: {}",
                match error {
                    GridError::Tempo => "템포는 0보다 커야 해요.",
                    GridError::TempoChanges => "템포 변화의 순서나 값이 올바르지 않아요.",
                    GridError::BeatsPerBar => "한 마디에는 박이 하나 이상 있어야 해요.",
                    GridError::BpmWithFollow =>
                        "BPM을 직접 정하면 박자를 따라가는 템포 맵을 함께 쓸 수 없어요.",
                    GridError::NoTempo =>
                        "박자가 시간 순서대로 이어지지 않아서 템포를 잴 수 없어요.",
                    GridError::QuantizeTooFine => "음표 맞춤 단위가 너무 촘촘해요.",
                }
            ),
            pipeline::Error::Write { path, reason } => {
                format!("{} 파일을 저장하지 못했어요: {reason}", path.display())
            }
            pipeline::Error::Cancelled => self.cancelled().into(),
        }
    }

    pub fn warning(self, warning: &Warning) -> String {
        let Lang::Ko = self else {
            return match warning {
                // The command line's wording names options the window does not have.
                Warning::FaintNotesDropped { count } => format!(
                    "Dropped {count} very faint note{}, most likely accompaniment heard through \
                     the separated vocal. Turn on \"{}\" under Advanced to keep them.",
                    if *count > 1 { "s" } else { "" },
                    self.keep_faint()
                ),
                Warning::TooFewBeats { bpm } => format!(
                    "Too few beats were detected to measure the tempo; {} BPM was assumed. Set \
                     the BPM under Advanced if you know it.",
                    general(*bpm)
                ),
                Warning::FollowsBeats => "The tempo of this recording is not steady, so the \
                                          project follows its beats with a tempo map. Choose \
                                          \"One fixed tempo\" under Advanced to get one tempo \
                                          instead."
                    .into(),
                Warning::UnsureTempo { bpm, agreement } => format!(
                    "The beat tracker was unsure in places; {} BPM is the tempo that {:.0}% of \
                     its beats agree on. Set the BPM under Advanced if the grid looks wrong.",
                    general(*bpm),
                    agreement * 100.0
                ),
                other => other.to_string(),
            };
        };
        match warning {
            Warning::NoLanguageSetting { language } => format!(
                "음표 모델에 {} 전용 설정이 없어서 언어 공통 모드로 받아 적었어요.",
                self.song_language_name(Some(language))
            ),
            Warning::FaintNotesDropped { count } => format!(
                "아주 작은 음표 {count}개를 뺐어요. 분리된 보컬에 섞여 들린 반주일 가능성이 \
                 높아요. 남기려면 고급 설정에서 \"{}\"를 켜세요.",
                self.keep_faint()
            ),
            Warning::NoNotes => {
                "노래하는 음표를 찾지 못했어요. 이 녹음에 목소리가 들어 있나요?".into()
            }
            Warning::TooFewBeats { bpm } => format!(
                "박자가 너무 적게 잡혀서 템포를 잴 수 없었어요. {} BPM으로 가정했어요. 템포를 \
                 알면 고급 설정에서 BPM을 직접 지정하세요.",
                general(*bpm)
            ),
            Warning::FollowsBeats => "이 녹음은 템포가 일정하지 않아서 박자를 따라가는 템포맵을 \
                                      넣었어요. 한 가지 템포로 고정하려면 고급 설정의 템포에서 \
                                      바꾸세요."
                .into(),
            Warning::Unsteady { residual_ms } => format!(
                "한 가지 템포로는 이 녹음에 딱 맞지 않아요 (박자가 격자에서 평균 \
                 {residual_ms:.0} ms 벗어나요). 격자선은 조금씩 어긋나지만 음표와 오디오는 서로 \
                 맞아요."
            ),
            Warning::UnsureTempo { bpm, agreement } => format!(
                "박자 추적이 일부 구간에서 확실하지 않았어요. {} BPM은 박자의 {:.0}%가 동의하는 \
                 템포예요. 격자가 이상해 보이면 고급 설정에서 BPM을 직접 지정하세요.",
                general(*bpm),
                agreement * 100.0
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn has_korean(text: &str) -> bool {
        text.chars().any(|c| ('가'..='힣').contains(&c))
    }

    fn errors() -> Vec<pipeline::Error> {
        let audio = [
            AudioError::NotFound(PathBuf::from("song.mp3")),
            AudioError::Unreadable {
                name: "song.xyz".into(),
                reason: "unknown format".into(),
                hint: Remedy::Ffmpeg,
            },
            AudioError::Unreadable {
                name: "surround.wav".into(),
                reason: "it has more than two channels".into(),
                hint: Remedy::FfmpegOrStereo,
            },
            AudioError::Empty("silence.wav".into()),
            AudioError::Ffmpeg {
                name: "song.wma".into(),
                detail: "Invalid data".into(),
            },
            AudioError::Write {
                path: PathBuf::from("out/vocals.wav"),
                reason: "disk full".into(),
            },
        ];
        let model = [
            ModelError::Download {
                url: "https://example.invalid/model".into(),
                reason: "timeout".into(),
            },
            ModelError::Checksum {
                url: "https://example.invalid/model".into(),
            },
            ModelError::Archive("The archive cannot be used".into()),
            ModelError::Unreadable {
                path: "config.json".into(),
                reason: "not found".into(),
            },
            ModelError::Write {
                path: "model.onnx".into(),
                reason: "disk full".into(),
            },
            ModelError::Load {
                what: "encoder.onnx".into(),
                reason: "broken".into(),
            },
            ModelError::Run {
                what: "Demucs",
                reason: "out of memory".into(),
            },
            ModelError::Unsupported("No GPU".into()),
        ];
        let grid = [
            GridError::Tempo,
            GridError::TempoChanges,
            GridError::BeatsPerBar,
            GridError::BpmWithFollow,
            GridError::NoTempo,
            GridError::QuantizeTooFine,
        ];
        let mut errors: Vec<pipeline::Error> = Vec::new();
        errors.extend(audio.into_iter().map(pipeline::Error::Audio));
        errors.extend(model.into_iter().map(pipeline::Error::Model));
        errors.extend(grid.into_iter().map(pipeline::Error::Grid));
        errors.push(pipeline::Error::Write {
            path: PathBuf::from("out/song.ustx"),
            reason: "read-only".into(),
        });
        errors
    }

    #[test]
    fn every_error_is_said_in_both_languages() {
        for error in errors() {
            let korean = Lang::Ko.error(&error);
            assert!(has_korean(&korean), "{korean}");
            let english = Lang::En.error(&error);
            assert_eq!(english, error.to_string());
            assert!(!has_korean(&english), "{english}");
        }
    }

    #[test]
    fn an_error_keeps_its_details_in_korean() {
        let all = errors();
        let text = Lang::Ko.error(&all[1]);
        for detail in ["song.xyz", "unknown format", "ffmpeg"] {
            assert!(text.contains(detail), "{text}");
        }
        assert_eq!(
            Lang::En.error(&all[1]),
            "song.xyz could not be read as audio: unknown format. Install ffmpeg to read more \
             formats"
        );
        let text = Lang::Ko.error(&all[6]);
        for detail in ["https://example.invalid/model", "timeout"] {
            assert!(text.contains(detail), "{text}");
        }
    }

    #[test]
    fn every_warning_is_said_in_both_languages() {
        let warnings = [
            Warning::NoLanguageSetting {
                language: "ko".into(),
            },
            Warning::FaintNotesDropped { count: 2 },
            Warning::NoNotes,
            Warning::TooFewBeats { bpm: 120.0 },
            Warning::FollowsBeats,
            Warning::Unsteady { residual_ms: 35.0 },
            Warning::UnsureTempo {
                bpm: 96.0,
                agreement: 0.7,
            },
        ];
        for warning in &warnings {
            let korean = Lang::Ko.warning(warning);
            assert!(has_korean(&korean), "{korean}");
            let english = Lang::En.warning(warning);
            assert!(!has_korean(&english) && !english.is_empty(), "{english}");
        }
    }

    #[test]
    fn every_step_is_said_in_both_languages() {
        let steps = [
            Step::Reading {
                file: "song.mp3".into(),
            },
            Step::Downloading(NoteModel::Medium.spec()),
            Step::Downloading(&melokopi::models::SEPARATION),
            Step::Downloading(&melokopi::models::BEATS),
            Step::Separating,
            Step::Transcribing {
                model: NoteModel::Medium,
                device: "cpu",
            },
            Step::FindingTempo,
            Step::Writing,
        ];
        for step in &steps {
            let korean = Lang::Ko.step(step);
            assert!(has_korean(&korean), "{korean}");
            let english = Lang::En.step(step);
            assert!(!has_korean(&english) && !english.is_empty(), "{english}");
        }
    }
}
