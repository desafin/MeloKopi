//! Everything the window says, in Korean and in English.

use melokopi::models::{ModelSpec, NoteModel};
use melokopi::pipeline::{self, Step, Warning, general};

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

    /// What went wrong. The details come from the engine and are in English.
    pub fn error(self, error: &pipeline::Error) -> String {
        error.to_string()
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
