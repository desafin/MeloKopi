//! Reporting progress, and stopping when the user has had enough.

/// The user cancelled the conversion. Travels up through every layer as an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// Called with the share of a step that is done, between 0 and 1. Returning [`Cancelled`]
/// stops the work at the next opportunity.
pub type Progress<'a> = &'a mut dyn FnMut(f32) -> Result<(), Cancelled>;
