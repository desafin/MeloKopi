//! The model-free parts of MeloKopi.
//!
//! MeloKopi turns the vocal melody of a song into an OpenUtau project. This crate holds
//! everything that does not need a model or an audio file:
//!
//! - [`slicer`] cuts a vocal recording into phrases at silences, for the note model.
//! - [`notes`] puts the model's output for each phrase back on the recording's time axis and
//!   drops notes that are only leaked accompaniment.
//! - [`timeline`] lays a tempo grid over the detected beats and places the notes on it.
//! - [`ustx`] and [`midi`] write the result.
//!
//! The crate is a port of the Python reference implementation (`src/melokopi`), and gives the
//! same results: the tests under `tests/` compare it with values recorded from the reference by
//! `tools/fixtures/make_fixtures.py`.

pub mod midi;
pub mod notes;
mod pynum;
pub mod slicer;
pub mod timeline;
pub mod ustx;

pub use notes::{PhraseNote, RawNote};
pub use slicer::{Chunk, Slicer};
pub use timeline::{Grid, GridFit, TickNote};
