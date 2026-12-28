//! Fetching the models and keeping them for the next run.
//!
//! No model ships with MeloKopi. Each is downloaded the first time it is needed, because the
//! licenses of the models differ from MeloKopi's own (see `THIRD_PARTY_NOTICES.md`), and every
//! download is checked against a pinned SHA-256 checksum before it is used.
//!
//! The GAME and Demucs models come from where their authors publish them. MeloKopi passes on
//! one model only, Beat This!, whose license allows that.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::progress::Cancelled;
use crate::runtime::ModelError;
use crate::weights;

/// A model MeloKopi can download.
#[derive(Debug, PartialEq, Eq)]
pub struct ModelSpec {
    /// Name of the model in the cache folder.
    pub name: &'static str,
    /// What the model is, for messages: "the GAME medium note model".
    pub title: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size_mb: u32,
    pub license: &'static str,
    /// Where the model comes from.
    pub source: &'static str,
    form: Form,
}

/// How a download becomes a model.
#[derive(Debug, PartialEq, Eq)]
enum Form {
    /// The download is the model file.
    File,
    /// A zip archive with these files of the model somewhere inside.
    Archive(&'static [&'static str]),
    /// The weights as their author publishes them, for a network MeloKopi carries.
    Weights(&'static Network),
}

/// A network without its weights. The weights in `graph` refer to the data file next to it,
/// which [`weights::assemble`] writes from the published weights.
#[derive(PartialEq, Eq)]
struct Network {
    graph: &'static [u8],
    graph_file: &'static str,
    data_file: &'static str,
    /// Which published tensor goes where in the data file.
    layout: &'static str,
    /// Checksum of the data file.
    sha256: &'static str,
}

impl std::fmt::Debug for Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Network({})", self.graph_file)
    }
}

const GAME_FILES: &[&str] = &[
    "config.json",
    "encoder.onnx",
    "segmenter.onnx",
    "estimator.onnx",
    "bd2dur.onnx",
];
const GAME_LICENSE: &str = "CC BY-NC-SA 4.0 (non-commercial use only)";
const GAME_SOURCE: &str = "https://github.com/openvpi/GAME";

// GAME 1.0.3 ONNX models. The checksums are the ones GitHub reports for the release assets.
static GAME_SMALL: ModelSpec = ModelSpec {
    name: "game-1.0.3-small",
    title: "the GAME small note model",
    url: "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
    sha256: "00ba0c64115b6b874d9ea4afd3e6cf822abda2a04e52569233b0a044fd40e4e8",
    size_mb: 43,
    license: GAME_LICENSE,
    source: GAME_SOURCE,
    form: Form::Archive(GAME_FILES),
};
static GAME_MEDIUM: ModelSpec = ModelSpec {
    name: "game-1.0.3-medium",
    title: "the GAME medium note model",
    url: "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip",
    sha256: "5b7a21e64c6310efac399f5d12838fffa70565be162436b5a4a65f290721e7d8",
    size_mb: 171,
    license: GAME_LICENSE,
    source: GAME_SOURCE,
    form: Form::Archive(GAME_FILES),
};
static GAME_LARGE: ModelSpec = ModelSpec {
    name: "game-1.0.3-large",
    title: "the GAME large note model",
    url: "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
    sha256: "8a5480539fe7d995800dc0efe149b83a1cd4f4e4a36aa2a1f7665f1765dcac08",
    size_mb: 344,
    license: GAME_LICENSE,
    source: GAME_SOURCE,
    form: Form::Archive(GAME_FILES),
};

/// Demucs `htdemucs`. Its author publishes the weights without a clear license, so they are
/// fetched from there, at the revision the checksums below belong to, and put into the
/// network on the user's computer.
pub static SEPARATION: ModelSpec = ModelSpec {
    name: "htdemucs-1",
    title: "the Demucs vocal separation model",
    url: "https://huggingface.co/adefossez/HTDemucs/resolve/\
          cbc8a9b1a87023b7fd74e7b3412e6321c0eab003/955717e8.safetensors",
    sha256: "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd",
    size_mb: 84,
    license: "unclear; trained on data that was for research use only. Do not assume \
              commercial use is allowed",
    source: "https://huggingface.co/adefossez/HTDemucs",
    form: Form::Weights(&HTDEMUCS),
};

/// The network of `htdemucs`, exported with `tools/export/export_demucs.py` and separated
/// from its weights with `tools/export/pack_demucs.py`, which prints the checksum.
static HTDEMUCS: Network = Network {
    graph: include_bytes!("../assets/htdemucs.onnx"),
    graph_file: "htdemucs.onnx",
    data_file: "htdemucs.data",
    layout: include_str!("../assets/htdemucs.layout"),
    sha256: "14d24313a6de7466e1c504bc73ee2260e7d6bf91e5fa69c6884bf3609a13fad8",
};

/// [Beat This!](https://github.com/CPJKU/beat_this) `final0`, converted to ONNX with
/// `tools/export/export_beat_this.py`. Its weights are MIT licensed, so MeloKopi passes the
/// converted file on.
pub static BEATS: ModelSpec = ModelSpec {
    name: "beat_this-final0-1.onnx",
    title: "the Beat This! beat tracking model",
    url: "https://github.com/desafin/MeloKopi/releases/download/models-v1/beat_this-final0.onnx",
    sha256: "06d4085b7bdd47e9f235d986961db6281c3e639a805abb0201ccb11956ad1b2a",
    size_mb: 81,
    license: "MIT",
    source: "https://github.com/desafin/MeloKopi/releases/tag/models-v1",
    form: Form::File,
};

/// Size of the GAME note model. Larger is slower and more accurate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NoteModel {
    Small,
    #[default]
    Medium,
    Large,
}

impl NoteModel {
    pub const ALL: [NoteModel; 3] = [NoteModel::Small, NoteModel::Medium, NoteModel::Large];

    pub fn name(self) -> &'static str {
        match self {
            NoteModel::Small => "small",
            NoteModel::Medium => "medium",
            NoteModel::Large => "large",
        }
    }

    pub fn spec(self) -> &'static ModelSpec {
        match self {
            NoteModel::Small => &GAME_SMALL,
            NoteModel::Medium => &GAME_MEDIUM,
            NoteModel::Large => &GAME_LARGE,
        }
    }
}

impl std::str::FromStr for NoteModel {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|model| model.name() == text)
            .ok_or_else(|| format!("unknown model '{text}'; choose small, medium or large"))
    }
}

/// Folder where downloaded models are kept: `$MELOKOPI_CACHE`, or `melokopi` in the user's
/// cache folder.
pub fn cache_dir() -> PathBuf {
    match std::env::var_os("MELOKOPI_CACHE").filter(|value| !value.is_empty()) {
        Some(folder) => PathBuf::from(folder),
        None => dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("melokopi"),
    }
}

/// What [`ensure`] is doing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fetch {
    /// A download has started.
    Started(&'static ModelSpec),
    /// The share of the download that is done, between 0 and 1.
    Progress(f32),
}

/// Where a model is, or will be, in the cache.
pub fn location(spec: &ModelSpec) -> PathBuf {
    cache_dir().join("models").join(spec.name)
}

/// Whether a model is in the cache already.
pub fn is_cached(spec: &ModelSpec) -> bool {
    let path = location(spec);
    match spec.form {
        Form::File => path.is_file(),
        Form::Archive(files) => files.iter().all(|file| path.join(file).is_file()),
        Form::Weights(network) => [network.graph_file, network.data_file]
            .iter()
            .all(|file| path.join(file).is_file()),
    }
}

/// The path of a model, downloading it first if it is not in the cache: the model file, or
/// for a model of several files that MeloKopi reads one by one, the folder that holds them.
pub fn ensure(
    spec: &'static ModelSpec,
    report: &mut dyn FnMut(Fetch) -> Result<(), Cancelled>,
) -> Result<PathBuf, ModelError> {
    let target = location(spec);
    let model = match spec.form {
        Form::File | Form::Archive(_) => target.clone(),
        Form::Weights(network) => target.join(network.graph_file),
    };
    if is_cached(spec) {
        return Ok(model);
    }
    report(Fetch::Started(spec))?;

    // Everything is prepared in a scratch folder and moved into place when it is complete, so
    // that an interrupted download never looks like a model.
    let models = cache_dir().join("models");
    let scratch = Scratch(models.join(format!(".download-{}-{}", std::process::id(), spec.name)));
    let _ = fs::remove_dir_all(&scratch.0);
    fs::create_dir_all(&scratch.0).map_err(|e| write_error(&scratch.0, e))?;

    let download = scratch.0.join("download");
    fetch(spec, &download, report)?;
    let ready = match spec.form {
        Form::File => download,
        Form::Archive(files) => {
            let unpacked = scratch.0.join("unpacked");
            fs::create_dir(&unpacked).map_err(|e| write_error(&unpacked, e))?;
            unpack(spec, files, &download, &unpacked)?;
            unpacked
        }
        Form::Weights(network) => {
            let built = scratch.0.join("built");
            fs::create_dir(&built).map_err(|e| write_error(&built, e))?;
            build(spec, network, &download, &built)?;
            built
        }
    };
    if target.is_dir() {
        fs::remove_dir_all(&target).map_err(|e| write_error(&target, e))?;
    }
    fs::rename(&ready, &target).map_err(|e| write_error(&target, e))?;
    Ok(model)
}

/// A folder that is removed when it goes out of scope.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_error(path: &Path, error: std::io::Error) -> ModelError {
    ModelError::Write {
        path: path.display().to_string(),
        reason: error.to_string(),
    }
}

/// Download `spec.url` into `target` and check it against the pinned checksum.
fn fetch(
    spec: &ModelSpec,
    target: &Path,
    report: &mut dyn FnMut(Fetch) -> Result<(), Cancelled>,
) -> Result<(), ModelError> {
    let failed = |reason: String| ModelError::Download {
        url: spec.url.into(),
        reason,
    };
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .user_agent(concat!("melokopi/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        // A download may take as long as it needs, but not stand still.
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into();
    let mut response = agent
        .get(spec.url)
        .call()
        .map_err(|e| failed(e.to_string()))?;
    let total = response
        .body()
        .content_length()
        .filter(|&length| length > 0);
    let mut reader = response.body_mut().as_reader();

    let mut file = File::create(target).map_err(|e| write_error(target, e))?;
    let mut digest = Sha256::new();
    let mut block = vec![0u8; 1 << 16];
    let mut done = 0u64;
    loop {
        let count = reader.read(&mut block).map_err(|e| failed(e.to_string()))?;
        if count == 0 {
            break;
        }
        file.write_all(&block[..count])
            .map_err(|e| write_error(target, e))?;
        digest.update(&block[..count]);
        done += count as u64;
        if let Some(total) = total {
            report(Fetch::Progress((done as f64 / total as f64).min(1.0) as f32))?;
        }
    }
    file.flush().map_err(|e| write_error(target, e))?;

    if checksum(digest) != spec.sha256 {
        return Err(ModelError::Checksum {
            url: spec.url.into(),
        });
    }
    Ok(())
}

/// Take the files of a model out of its zip archive, wherever in the archive they are.
///
/// Only the files MeloKopi knows by name are written, each directly into `destination`, so
/// nothing in the archive can end up anywhere else.
fn unpack(
    spec: &ModelSpec,
    files: &[&str],
    archive: &Path,
    destination: &Path,
) -> Result<(), ModelError> {
    let broken = |reason: String| {
        ModelError::Archive(format!(
            "The archive from {} cannot be used: {reason}",
            spec.url
        ))
    };
    let file = File::open(archive).map_err(|e| broken(e.to_string()))?;
    let mut bundle = zip::ZipArchive::new(file).map_err(|e| broken(e.to_string()))?;

    // The files of the model, by the folder of the archive they are in.
    let mut folders: BTreeMap<PathBuf, BTreeMap<&str, usize>> = BTreeMap::new();
    for index in 0..bundle.len() {
        let entry = bundle.by_index(index).map_err(|e| broken(e.to_string()))?;
        if entry.is_dir() {
            continue;
        }
        let Some(path) = entry.enclosed_name() else {
            return Err(broken(format!("unsafe path {:?}", entry.name())));
        };
        let wanted = files
            .iter()
            .find(|&&file| path.file_name().is_some_and(|n| n == file));
        if let Some(&wanted) = wanted {
            let folder = path.parent().unwrap_or(Path::new("")).to_path_buf();
            folders.entry(folder).or_default().insert(wanted, index);
        }
    }
    let Some(found) = folders
        .into_values()
        .find(|found| found.len() == files.len())
    else {
        return Err(broken("it does not contain the model".into()));
    };
    for (name, index) in found {
        let mut entry = bundle.by_index(index).map_err(|e| broken(e.to_string()))?;
        let path = destination.join(name);
        let mut out = File::create(&path).map_err(|e| write_error(&path, e))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| broken(format!("{name}: {e}")))?;
    }
    Ok(())
}

/// Write a network and, from the downloaded `published` weights, its data file.
fn build(
    spec: &ModelSpec,
    network: &Network,
    published: &Path,
    destination: &Path,
) -> Result<(), ModelError> {
    let unusable = |reason: String| {
        ModelError::Archive(format!(
            "The weights from {} cannot be used: {reason}",
            spec.url
        ))
    };
    let graph = destination.join(network.graph_file);
    fs::write(&graph, network.graph).map_err(|e| write_error(&graph, e))?;

    let data = destination.join(network.data_file);
    let mut source = File::open(published).map_err(|e| unusable(e.to_string()))?;
    let mut out = BufWriter::new(File::create(&data).map_err(|e| write_error(&data, e))?);
    let found = match weights::assemble(&mut source, network.layout, &mut out) {
        Ok(found) => found,
        Err(weights::Problem::Weights(reason)) => return Err(unusable(reason)),
        Err(weights::Problem::Write(error)) => return Err(write_error(&data, error)),
    };
    out.flush().map_err(|e| write_error(&data, e))?;
    if found != network.sha256 {
        return Err(unusable(
            "they do not give the model MeloKopi was made for".into(),
        ));
    }
    Ok(())
}

/// A finished checksum the way it is written down: 64 hexadecimal digits.
pub(crate) fn checksum(digest: Sha256) -> String {
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::tests::{halves, safetensors};

    fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        for (name, content) in entries {
            writer.start_file(*name, options).unwrap();
            writer.write_all(content).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    fn spec(files: &'static [&'static str]) -> ModelSpec {
        ModelSpec {
            name: "test",
            title: "a test model",
            url: "https://example.invalid/model.zip",
            sha256: "",
            size_mb: 1,
            license: "none",
            source: "nowhere",
            form: Form::Archive(files),
        }
    }

    fn scratch(name: &str) -> Scratch {
        let folder =
            std::env::temp_dir().join(format!("melokopi-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        Scratch(folder)
    }

    fn unpack_into(
        name: &str,
        bytes: &[u8],
        files: &'static [&'static str],
    ) -> (Scratch, Result<(), ModelError>) {
        let folder = scratch(name);
        let zip = folder.0.join("model.zip");
        fs::write(&zip, bytes).unwrap();
        let out = folder.0.join("out");
        fs::create_dir(&out).unwrap();
        let result = unpack(&spec(files), files, &zip, &out);
        (folder, result)
    }

    #[test]
    fn the_model_is_found_in_a_folder_of_the_archive() {
        let bytes = archive(&[
            ("README.md", b"hello"),
            ("other/a.onnx", b"not this one"),
            ("GAME-medium/a.onnx", b"model a"),
            ("GAME-medium/config.json", b"{}"),
            ("GAME-medium/extra.onnx", b"not needed"),
        ]);
        let (folder, result) = unpack_into("folder", &bytes, &["a.onnx", "config.json"]);
        result.unwrap();
        let out = folder.0.join("out");
        assert_eq!(fs::read(out.join("a.onnx")).unwrap(), b"model a");
        assert_eq!(fs::read(out.join("config.json")).unwrap(), b"{}");
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
    }

    #[test]
    fn the_model_is_found_at_the_top_of_the_archive() {
        let bytes = archive(&[("config.json", b"{}"), ("a.onnx", b"model a")]);
        let (folder, result) = unpack_into("top", &bytes, &["a.onnx", "config.json"]);
        result.unwrap();
        assert_eq!(fs::read(folder.0.join("out/a.onnx")).unwrap(), b"model a");
    }

    #[test]
    fn an_archive_without_the_model_is_refused() {
        let bytes = archive(&[("one/a.onnx", b"a"), ("two/config.json", b"{}")]);
        let (folder, result) = unpack_into("without", &bytes, &["a.onnx", "config.json"]);
        assert!(matches!(result, Err(ModelError::Archive(_))), "{result:?}");
        assert_eq!(fs::read_dir(folder.0.join("out")).unwrap().count(), 0);

        let (_folder, result) = unpack_into("garbage", b"not a zip file", &["a.onnx"]);
        assert!(matches!(result, Err(ModelError::Archive(_))), "{result:?}");
    }

    #[test]
    fn paths_that_leave_the_archive_are_refused() {
        let bytes = archive(&[("../../a.onnx", b"escaped"), ("config.json", b"{}")]);
        let (folder, result) = unpack_into("unsafe", &bytes, &["a.onnx", "config.json"]);
        assert!(matches!(result, Err(ModelError::Archive(_))), "{result:?}");
        assert!(!folder.0.join("a.onnx").exists());
        assert!(!folder.0.parent().unwrap().join("a.onnx").exists());
    }

    fn network(sha256: &'static str) -> Network {
        Network {
            graph: b"the network",
            graph_file: "net.onnx",
            data_file: "net.data",
            layout: "matrix t\nbias\n",
            sha256,
        }
    }

    fn published(folder: &Scratch) -> PathBuf {
        let path = folder.0.join("published.safetensors");
        let file = safetensors(&[
            ("bias", "F16", &[1], halves(&[0xc000])),
            ("matrix", "F16", &[1, 2], halves(&[0x3c00, 0x4000])),
        ]);
        fs::write(&path, file).unwrap();
        path
    }

    #[test]
    fn a_network_gets_its_weights_from_the_published_file() {
        let folder = scratch("build");
        let weights = published(&folder);
        // 1, 2 and -2 as 32-bit floats.
        let data: Vec<u8> = [1.0f32, 2.0, -2.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let sha256: &'static str = checksum(Sha256::new().chain_update(&data)).leak();

        build(&spec(&[]), &network(sha256), &weights, &folder.0).unwrap();
        assert_eq!(fs::read(folder.0.join("net.onnx")).unwrap(), b"the network");
        assert_eq!(fs::read(folder.0.join("net.data")).unwrap(), data);
    }

    #[test]
    fn weights_that_give_another_model_are_refused() {
        let folder = scratch("other");
        let weights = published(&folder);
        let result = build(&spec(&[]), &network("0000"), &weights, &folder.0);
        assert!(matches!(result, Err(ModelError::Archive(_))), "{result:?}");

        let garbage = folder.0.join("garbage");
        fs::write(&garbage, b"not weights").unwrap();
        let result = build(&spec(&[]), &network("0000"), &garbage, &folder.0);
        assert!(matches!(result, Err(ModelError::Archive(_))), "{result:?}");
    }

    #[test]
    fn the_demucs_network_and_its_layout_belong_together() {
        let layout = HTDEMUCS.layout;
        assert_eq!(layout.lines().count(), 533);
        assert!(layout.lines().all(|line| !line.trim().is_empty()));
        // Every weight of the network points into the data file, and none is inside it:
        // the network is a small fraction of the 168 MB the weights take.
        let name = HTDEMUCS.data_file.as_bytes();
        let references = HTDEMUCS
            .graph
            .windows(name.len())
            .filter(|window| *window == name)
            .count();
        assert_eq!(references, layout.lines().count());
        assert!(HTDEMUCS.graph.len() < 1_000_000);
    }

    #[test]
    fn note_models_are_named() {
        for model in NoteModel::ALL {
            assert_eq!(model.name().parse::<NoteModel>(), Ok(model));
            assert!(model.spec().name.ends_with(model.name()));
        }
        assert!("huge".parse::<NoteModel>().is_err());
        assert_eq!(NoteModel::default(), NoteModel::Medium);
    }
}
