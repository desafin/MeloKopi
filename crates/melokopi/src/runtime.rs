//! ONNX Runtime, which runs every model.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;

use crate::progress::Cancelled;

/// A model could not be fetched, loaded or run.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("Could not download {url}: {reason}")]
    Download { url: String, reason: String },
    #[error(
        "Checksum mismatch for {url}. The download was discarded; try again, and if it keeps \
         failing the published file may have changed."
    )]
    Checksum { url: String },
    #[error("{0}")]
    Archive(String),
    #[error("Cannot read {path}: {reason}")]
    Unreadable { path: String, reason: String },
    #[error("Cannot write {path}: {reason}")]
    Write { path: String, reason: String },
    #[error("{what} could not be loaded: {reason}")]
    Load { what: String, reason: String },
    #[error("{what} could not be run: {reason}")]
    Run { what: &'static str, reason: String },
    #[error("{0}")]
    Unsupported(String),
    #[error("Cancelled")]
    Cancelled,
}

impl From<Cancelled> for ModelError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Where the models run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// The fastest device this build can use.
    #[default]
    Auto,
    Cpu,
    Cuda,
}

/// ONNX Runtime allows one environment per process, so it is made once and kept: a program
/// that converts several songs makes a [`Runtime`] for each of them.
fn environment() -> Result<Environment, ModelError> {
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            let builder = ort::init().with_name("melokopi").with_telemetry(false);
            builder.build().map_err(|e| e.to_string())
        })
        .clone()
        .map_err(|reason| ModelError::Load {
            what: "ONNX Runtime".into(),
            reason,
        })
}

/// The ONNX Runtime environment that all sessions share.
pub struct Runtime {
    environment: Environment,
}

impl Runtime {
    pub fn new(device: Device) -> Result<Self, ModelError> {
        if device == Device::Cuda {
            return Err(ModelError::Unsupported(
                "This build of MeloKopi runs the models on the CPU only. Use --device cpu.".into(),
            ));
        }
        let environment = environment()?;
        Ok(Self { environment })
    }

    /// Name of the device the models run on, for messages.
    pub fn device(&self) -> &'static str {
        "cpu"
    }

    /// Load a model file.
    pub fn load(&self, path: &Path) -> Result<Session, ModelError> {
        let failed = |e: ort::Error| ModelError::Load {
            what: file_name(path),
            reason: e.to_string(),
        };
        Session::builder(&self.environment)
            .map_err(failed)?
            .commit_from_file(path)
            .map_err(failed)
    }

    /// Load a model held in memory. `name` is what error messages call it.
    pub fn load_bytes(&self, name: &str, bytes: &[u8]) -> Result<Session, ModelError> {
        let failed = |e: ort::Error| ModelError::Load {
            what: name.into(),
            reason: e.to_string(),
        };
        Session::builder(&self.environment)
            .map_err(failed)?
            .commit_from_memory(bytes)
            .map_err(failed)
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into(),
    )
}

/// Turn an ONNX Runtime error while running `what` into a [`ModelError`].
pub(crate) fn run_error(what: &'static str) -> impl Fn(ort::Error) -> ModelError {
    move |e| ModelError::Run {
        what,
        reason: e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runtime_can_be_made_more_than_once() {
        for _ in 0..3 {
            let runtime = Runtime::new(Device::Auto).expect("a runtime");
            assert_eq!(runtime.device(), "cpu");
        }
        assert!(matches!(
            Runtime::new(Device::Cuda),
            Err(ModelError::Unsupported(_))
        ));
    }
}
