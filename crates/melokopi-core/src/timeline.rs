//! Mapping between seconds in the recording and ticks in the project.
//!
//! OpenUtau, like MIDI, counts time in ticks: 480 per quarter note. To make the notes sit on the
//! editor's grid, MeloKopi lays a tempo grid over the recording, built from the detected beats,
//! and shifts the whole song so that bars start on bar lines. A song recorded to a click gets
//! one constant tempo. A song whose tempo wanders gets a tempo map that follows its beats bar by
//! bar.
//!
//! Notes and audio go through the same mapping, so they stay in sync however good or bad the
//! tempo estimate is. Only the position of the grid lines depends on it.

use crate::notes::RawNote;
use crate::pynum::{
    float_order, floor_mod, linspace, mean, median, most_common, round_digits, round_half_even,
};

pub const TICKS_PER_BEAT: i64 = 480;

/// Lowest note OpenUtau's piano roll shows (C1).
pub const MIN_TONE: u8 = 24;
/// Highest note OpenUtau's piano roll shows (B7).
pub const MAX_TONE: u8 = 107;

/// A constant tempo "fits" when detected beats stray less than this from its grid (RMS).
pub const STEADY_LIMIT_MS: f64 = 50.0;

/// Share of the detected beats that must sit on one steady grid for the tempo to count as steady
/// although no straight line fits them. Measured on recordings with a known tempo: steady songs
/// the tracker struggled with reach 0.86 to 1.0, a freely drifting one 0.49.
pub const CONSENSUS_SHARE: f64 = 0.8;

/// A grid or a fit that cannot be made from the given values.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GridError {
    #[error("the tempo must be positive")]
    Tempo,
    #[error("tempo changes must have ascending ticks and positive tempos")]
    TempoChanges,
    #[error("a bar must have at least one beat")]
    BeatsPerBar,
    #[error("a fixed bpm and a tempo map that follows the beats exclude each other")]
    BpmWithFollow,
    #[error("the beats do not advance in time, so no tempo can be measured")]
    NoTempo,
    #[error("quantize is too fine for a 480-tick quarter note")]
    QuantizeTooFine,
}

/// A tempo grid laid over the recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    bpm: f64,
    origin: f64,
    beats_per_bar: u32,
    changes: Vec<(i64, f64)>,
    /// Per tempo segment: first tick, time of that tick in seconds, tempo.
    segments: Vec<(i64, f64, f64)>,
}

impl Grid {
    /// A grid with tempo `bpm` at tick 0.
    ///
    /// `origin` is the time in seconds that falls on tick 0. It is never positive in a grid
    /// MeloKopi fits, so the audio starts at tick >= 0. `changes` are later tempo changes as
    /// `(tick, bpm)`, in ascending tick order.
    pub fn new(
        bpm: f64,
        origin: f64,
        beats_per_bar: u32,
        changes: Vec<(i64, f64)>,
    ) -> Result<Self, GridError> {
        let mut last = 0;
        for &(tick, bpm) in &changes {
            if tick <= last || bpm <= 0.0 {
                return Err(GridError::TempoChanges);
            }
            last = tick;
        }
        if bpm <= 0.0 {
            return Err(GridError::Tempo);
        }
        if beats_per_bar == 0 {
            return Err(GridError::BeatsPerBar);
        }

        let mut segments: Vec<(i64, f64, f64)> = Vec::with_capacity(changes.len() + 1);
        let mut seconds = origin;
        for (tick, bpm) in std::iter::once((0, bpm)).chain(changes.iter().copied()) {
            if let Some(&(last_tick, _, last_bpm)) = segments.last() {
                seconds += (tick - last_tick) as f64 / TICKS_PER_BEAT as f64 * 60.0 / last_bpm;
            }
            segments.push((tick, seconds, bpm));
        }
        Ok(Self {
            bpm,
            origin,
            beats_per_bar,
            changes,
            segments,
        })
    }

    /// One tempo in 4/4, with the recording starting at tick 0.
    pub fn constant(bpm: f64) -> Result<Self, GridError> {
        Self::new(bpm, 0.0, 4, Vec::new())
    }

    /// Tempo at tick 0.
    pub fn bpm(&self) -> f64 {
        self.bpm
    }

    /// Time in seconds that falls on tick 0.
    pub fn origin(&self) -> f64 {
        self.origin
    }

    pub fn beats_per_bar(&self) -> u32 {
        self.beats_per_bar
    }

    /// Tempo changes after tick 0 as `(tick, bpm)`.
    pub fn changes(&self) -> &[(i64, f64)] {
        &self.changes
    }

    /// Every tempo of the project as `(tick, bpm)`, starting at tick 0.
    pub fn tempos(&self) -> Vec<(i64, f64)> {
        self.segments
            .iter()
            .map(|&(tick, _, bpm)| (tick, bpm))
            .collect()
    }

    /// Position of a time in the recording, in fractional ticks.
    pub fn exact_tick(&self, seconds: f64) -> f64 {
        let after = self
            .segments
            .partition_point(|&(_, start, _)| start <= seconds);
        let (tick, start, bpm) = self.segments[after.saturating_sub(1)];
        tick as f64 + (seconds - start) * bpm / 60.0 * TICKS_PER_BEAT as f64
    }

    /// Tick nearest to a time in the recording.
    pub fn tick(&self, seconds: f64) -> i64 {
        round_half_even(self.exact_tick(seconds))
    }

    /// Time in the recording of a (fractional) tick.
    pub fn seconds(&self, tick: f64) -> f64 {
        let after = self
            .segments
            .partition_point(|&(first, _, _)| first as f64 <= tick);
        let (first, start, bpm) = self.segments[after.saturating_sub(1)];
        start + (tick - first as f64) / TICKS_PER_BEAT as f64 * 60.0 / bpm
    }

    /// Tick at which the recording itself begins.
    pub fn audio_start_tick(&self) -> i64 {
        self.tick(0.0)
    }

    pub fn ticks_per_bar(&self) -> i64 {
        i64::from(self.beats_per_bar) * TICKS_PER_BEAT
    }

    /// Slowest and fastest tempo in the project.
    pub fn bpm_range(&self) -> (f64, f64) {
        let mut slowest = self.bpm;
        let mut fastest = self.bpm;
        for &(_, bpm) in &self.changes {
            if bpm < slowest {
                slowest = bpm;
            }
            if bpm > fastest {
                fastest = bpm;
            }
        }
        (slowest, fastest)
    }
}

/// A [`Grid`] and how it relates to the detected beats.
#[derive(Debug, Clone, PartialEq)]
pub struct GridFit {
    pub grid: Grid,
    /// Number of beats that were given.
    pub beat_count: usize,
    /// RMS distance between the detected beats and the best constant-tempo grid.
    pub residual_ms: f64,
    /// Whether one constant tempo fits the beats.
    pub steady: bool,
    /// Whether the grid is a tempo map that follows the beats.
    pub follows_beats: bool,
    /// Share of the detected beats that lie on the grid, when the tempo had to be found by
    /// majority because the tracker lost its footing in places. None for an ordinary fit.
    pub agreement: Option<f64>,
}

/// Drop measurement noise: 127.994 becomes 128, 93.4871 becomes 93.49.
fn clean_bpm(bpm: f64) -> f64 {
    let nearest = bpm.round_ties_even();
    if (bpm - nearest).abs() < 0.02 {
        nearest
    } else {
        round_digits(bpm, 2)
    }
}

/// The beat period the tracker reports for most of the song's duration.
///
/// A plain median over the intervals would favour passages counted in double time, simply
/// because they contain twice as many intervals per second.
fn typical_period(times: &[f64]) -> f64 {
    let mut intervals = differences(times);
    intervals.sort_by(float_order);
    let mut covered = Vec::with_capacity(intervals.len());
    let mut total = 0.0;
    for interval in &intervals {
        total += interval;
        covered.push(total);
    }
    let half = total / 2.0;
    intervals[covered.partition_point(|&reached| reached < half)]
}

/// Undo double-time or half-time counting relative to `reference`.
///
/// A spacing close to a whole multiple or fraction of the reference is the same tempo counted
/// differently and is scaled back. Anything else is a different tempo and is returned as is.
fn same_octave(spacing: f64, reference: f64) -> f64 {
    let ratio = spacing.max(reference) / spacing.min(reference);
    let factor = ratio.round_ties_even();
    if factor < 2.0 || (ratio - factor).abs() >= 0.12 * factor {
        return spacing;
    }
    if spacing > reference {
        spacing / factor
    } else {
        spacing * factor
    }
}

/// Give every detected beat its beat number.
///
/// Beat trackers sometimes miss a beat, stumble, or report off-beats as well for a while. A
/// detection counts as a beat when it lies within a quarter period of where a beat is expected.
/// A gap of two periods advances the number by two; detections in between are dropped.
///
/// With `adapt` the expected period follows the performance. It is read from the next few
/// detections when they are evenly spaced, else from the last few, else left as it is, so a
/// passage where the tracker stumbles cannot bend it. Evenly spaced detections that keep
/// missing the expected beats mean the tracker has shifted, and the grid shifts with it.
fn number_beats(times: &[f64], mut period: f64, adapt: bool) -> (Vec<f64>, Vec<i64>) {
    let intervals = differences(times);
    // Median of `intervals[first..last]` if those are evenly spaced.
    let even_spacing = |first: usize, last: usize| -> Option<f64> {
        let last = last.min(intervals.len());
        if last < first + 4 {
            return None;
        }
        let window = &intervals[first..last];
        let spacing = median(window);
        let (mut low, mut high) = (window[0], window[0]);
        for &interval in window {
            low = low.min(interval);
            high = high.max(interval);
        }
        (high - low < 0.2 * spacing).then_some(spacing)
    };

    let mut kept = vec![times[0]];
    let mut numbers = vec![0i64];
    let mut missed = 0;
    for (i, &time) in times.iter().enumerate().skip(1) {
        // Detection i closes interval i - 1.
        let mut local = None;
        if adapt {
            local = even_spacing(i - 1, i + 4).or_else(|| even_spacing(i.saturating_sub(6), i - 1));
            if let Some(local) = local {
                period = same_octave(local, period);
            }
        }
        let gap = time - kept[kept.len() - 1];
        let step = round_half_even(gap / period).max(1);
        let on_grid = (gap / period - step as f64).abs() <= 0.25;
        // Evenly spaced detections that missed three times in a row: the tracker has shifted.
        let shifted = local.is_some() && missed >= 3;
        if !(on_grid || shifted) {
            missed += 1;
            continue;
        }
        kept.push(time);
        numbers.push(numbers[numbers.len() - 1] + step);
        missed = 0;
    }
    (kept, numbers)
}

/// Slope and intercept of the least-squares line through `(x, y)`.
fn line_fit(x: &[i64], y: &[f64]) -> (f64, f64) {
    let count = x.len() as f64;
    let mean_x = x.iter().map(|&v| v as f64).sum::<f64>() / count;
    let mean_y = y.iter().sum::<f64>() / count;
    let (mut cross, mut spread) = (0.0, 0.0);
    for (&x, &y) in x.iter().zip(y) {
        let dx = x as f64 - mean_x;
        cross += dx * (y - mean_y);
        spread += dx * dx;
    }
    let slope = cross / spread;
    (slope, mean_y - slope * mean_x)
}

/// The best single tempo for numbered beats: BPM, time of beat 0, RMS residual in ms.
fn constant_fit(kept: &[f64], index: &[i64], bpm: Option<f64>) -> (f64, f64, f64) {
    let bpm = bpm.unwrap_or_else(|| {
        let (mut slope, intercept) = line_fit(index, kept);
        let distance: Vec<f64> = kept
            .iter()
            .zip(index)
            .map(|(&time, &number)| (time - (intercept + slope * number as f64)).abs())
            .collect();
        // Fit once more without the beats the tracker clearly misplaced.
        let limit = (3.0 * median(&distance)).max(0.05);
        let good = distance.iter().filter(|&&d| d <= limit).count();
        if (8..kept.len()).contains(&good) {
            let (index, kept): (Vec<i64>, Vec<f64>) = index
                .iter()
                .zip(kept)
                .zip(&distance)
                .filter(|(_, d)| **d <= limit)
                .map(|((&number, &time), _)| (number, time))
                .unzip();
            slope = line_fit(&index, &kept).0;
        }
        clean_bpm(60.0 / slope)
    });
    let period = 60.0 / bpm;
    let offsets: Vec<f64> = kept
        .iter()
        .zip(index)
        .map(|(&time, &number)| time - period * number as f64)
        .collect();
    let anchor = median(&offsets);
    let squares: Vec<f64> = kept
        .iter()
        .zip(index)
        .map(|(&time, &number)| {
            let residual = time - (anchor + period * number as f64);
            residual * residual
        })
        .collect();
    (bpm, anchor, mean(&squares).sqrt() * 1000.0)
}

/// The beats that agree on one steady grid, if most of them do.
///
/// A tracker that slips by half a beat for a while, or stumbles through a passage it cannot
/// follow, leaves beats that no straight line fits although the song never changes tempo.
/// Every tempo within 8 % of `period` is scored by how many detections lie on its beat or
/// half-beat lines. When the best one holds at least [`CONSENSUS_SHARE`] of them, the detections
/// on its beat lines are returned with their beat numbers, and the share. Otherwise None.
fn consensus(times: &[f64], period: f64) -> Option<(Vec<f64>, Vec<i64>, f64)> {
    let count = times.len();
    let (mut best_share, mut best_unit, mut best_offset) = (0.0, 0.0, 0.0);
    let mut phase = vec![0.0f64; count];
    for candidate in linspace(period / 1.08, period * 1.08, 1601) {
        let unit = candidate / 2.0; // half a beat
        let tolerance = 0.04f64.min(0.12 * unit) / unit;
        for (phase, &time) in phase.iter_mut().zip(times) {
            *phase = floor_mod(time / unit, 1.0);
        }
        phase.sort_by(float_order);
        // Detections in the window of two tolerances that starts at each one. The window may
        // wrap around from the end of the cycle to its start.
        let width = 2.0 * tolerance;
        let (mut first, mut most) = (0, 0);
        for (i, &from) in phase.iter().enumerate() {
            let to = from + width;
            let up_to =
                phase.partition_point(|&p| p <= to) + phase.partition_point(|&p| p + 1.0 <= to);
            let inside = up_to - i;
            if inside > most {
                (first, most) = (i, inside);
            }
        }
        let share = most as f64 / count as f64;
        if share > best_share {
            best_share = share;
            best_unit = unit;
            best_offset = floor_mod(phase[first] + tolerance, 1.0) * unit;
        }
    }
    if best_share < CONSENSUS_SHARE {
        return None;
    }

    let limit = 0.04f64.min(0.12 * best_unit);
    let lines: Vec<i64> = times
        .iter()
        .map(|&time| ((time - best_offset) / best_unit).round_ties_even() as i64)
        .collect();
    let near: Vec<bool> = times
        .iter()
        .zip(&lines)
        .map(|(&time, &line)| (time - (best_offset + line as f64 * best_unit)).abs() <= limit)
        .collect();
    // Of the two interleaved sets of lines, the beats are the one the tracker chose more often.
    let on = |parity: i64| {
        near.iter()
            .zip(&lines)
            .filter(|&(&near, &line)| near && line.rem_euclid(2) == parity)
            .count()
    };
    let odd = i64::from(on(1) > on(0));
    let mut chosen: Vec<(i64, f64)> = times
        .iter()
        .zip(&lines)
        .zip(&near)
        .filter(|&((_, &line), &near)| near && line.rem_euclid(2) == odd)
        .map(|((&time, &line), _)| ((line - odd).div_euclid(2), time))
        .collect();
    // One detection per beat number: the first, in order of beat number.
    chosen.sort_by_key(|&(number, _)| number);
    chosen.dedup_by_key(|&mut (number, _)| number);
    if chosen.len() < 8 {
        return None;
    }
    let first_number = chosen[0].0;
    Some((
        chosen.iter().map(|&(_, time)| time).collect(),
        chosen
            .iter()
            .map(|&(number, _)| number - first_number)
            .collect(),
        best_share,
    ))
}

/// Lay a tempo grid over beat times given in seconds.
///
/// `bpm` fixes one tempo for the whole song; only the position of the grid is fitted then.
/// `follow` chooses between a tempo map that follows the beats (`Some(true)`) and one constant
/// tempo (`Some(false)`). With `None` the constant tempo is used when it fits the beats and the
/// tempo map when it does not.
///
/// With fewer than eight beats there is nothing to fit, and the result is 120 BPM (or `bpm`)
/// starting at time zero.
pub fn fit_grid(
    beats: &[f64],
    downbeats: &[f64],
    bpm: Option<f64>,
    follow: Option<bool>,
) -> Result<GridFit, GridError> {
    if bpm.is_some() && follow == Some(true) {
        return Err(GridError::BpmWithFollow);
    }
    if bpm.is_some_and(|bpm| !(bpm > 0.0 && bpm.is_finite())) {
        return Err(GridError::Tempo);
    }
    let mut times = beats.to_vec();
    times.sort_by(float_order);
    let fallback = || -> Result<GridFit, GridError> {
        Ok(GridFit {
            grid: Grid::constant(bpm.unwrap_or(120.0))?,
            beat_count: times.len(),
            residual_ms: 0.0,
            steady: false,
            follows_beats: false,
            agreement: None,
        })
    };
    if times.len() < 8 {
        return fallback();
    }
    let typical = match bpm {
        Some(bpm) => 60.0 / bpm,
        None => typical_period(&times),
    };
    if typical.is_nan() || typical <= 0.0 {
        return Err(GridError::NoTempo);
    }
    let (mut kept, mut index) = number_beats(&times, typical, bpm.is_none());
    if kept.len() < 8 {
        return fallback();
    }

    // The best single tempo, and how far the beats are from it.
    let (mut constant_bpm, mut anchor, mut residual_ms) = constant_fit(&kept, &index, bpm);
    let mut steady = residual_ms < STEADY_LIMIT_MS;
    let mut agreement = None;
    if bpm.is_none() && !steady && follow != Some(true) {
        // No straight line fits. Before concluding that the tempo moves, see whether most of
        // the beats agree on one tempo and the rest are the tracker's stumbles.
        if let Some((agreed, numbers, share)) = consensus(&times, 60.0 / constant_bpm) {
            (kept, index, agreement) = (agreed, numbers, Some(share));
            (constant_bpm, anchor, residual_ms) = constant_fit(&kept, &index, None);
            steady = residual_ms < STEADY_LIMIT_MS;
        }
    }
    let mut period = 60.0 / constant_bpm;

    let (beats_per_bar, phase) = bar_phase(&kept, &index, downbeats);
    let follow = follow.unwrap_or(bpm.is_none() && !steady);

    if follow {
        // Beat number 0 is the first detected beat. Extend the opening tempo back to time zero.
        let span = 8.min(kept.len() - 1);
        period = (kept[span] - kept[0]) / (index[span] - index[0]) as f64;
        anchor = kept[0];
    }
    // Beat number at or before time zero that starts a bar. Its time becomes tick 0.
    let beat_at_zero = (-anchor / period + 1e-9).floor() as i64;
    let first_bar_beat = beat_at_zero - (beat_at_zero - phase).rem_euclid(i64::from(beats_per_bar));
    let start = anchor + period * first_bar_beat as f64;
    let origin = if start < 0.0 { start } else { 0.0 };

    let grid = if follow {
        let numbers: Vec<i64> = index.iter().map(|number| number - first_bar_beat).collect();
        let tempos = tempo_map(&kept, &numbers, origin, beats_per_bar);
        Grid::new(tempos[0].1, origin, beats_per_bar, tempos[1..].to_vec())?
    } else {
        Grid::new(constant_bpm, origin, beats_per_bar, Vec::new())?
    };
    Ok(GridFit {
        grid,
        beat_count: times.len(),
        residual_ms,
        steady,
        follows_beats: follow,
        agreement,
    })
}

/// Tempo changes that put the first beat of every bar exactly on its bar line.
///
/// `numbers` count beats from tick 0, so beat `n` belongs at tick `480 * n`.
fn tempo_map(times: &[f64], numbers: &[i64], origin: f64, beats_per_bar: u32) -> Vec<(i64, f64)> {
    let per_beat: Vec<f64> = times
        .windows(2)
        .zip(numbers.windows(2))
        .map(|(time, number)| (time[1] - time[0]) / (number[1] - number[0]) as f64)
        .collect();
    let typical = 60.0 / median(&per_beat);
    let mut anchors: Vec<(i64, f64)> = numbers
        .iter()
        .zip(times)
        .filter(|&(&number, _)| number.rem_euclid(i64::from(beats_per_bar)) == 0)
        .map(|(&number, &time)| (number * TICKS_PER_BEAT, time))
        .collect();
    let last = (
        numbers[numbers.len() - 1] * TICKS_PER_BEAT,
        times[times.len() - 1],
    );
    if anchors.last() != Some(&last) {
        anchors.push(last); // fit the final, incomplete bar too
    }

    let mut tempos: Vec<(i64, f64)> = Vec::new();
    let (mut tick, mut seconds) = (0i64, origin);
    for (next_tick, next_seconds) in anchors {
        if next_tick <= tick || next_seconds - seconds < 1e-3 {
            continue;
        }
        let beats = (next_tick - tick) as f64 / TICKS_PER_BEAT as f64;
        let bpm = beats * 60.0 / (next_seconds - seconds);
        // A tracker glitch must not produce an absurd bar; the next bar catches up.
        let bpm = round_digits(bpm.max(typical / 2.0).min(typical * 2.0), 3);
        if tempos.last().is_none_or(|&(_, last)| last != bpm) {
            tempos.push((tick, bpm));
        }
        // Continue from where this tempo really puts the bar line, so rounding cannot add up.
        seconds += beats * 60.0 / bpm;
        tick = next_tick;
    }
    if tempos.is_empty() {
        tempos.push((0, round_digits(typical, 3)));
    }
    tempos
}

/// Beats per bar, and the beat number (modulo that) on which bars start.
///
/// Falls back to 4/4 starting on the first beat when the downbeats do not agree on a meter.
fn bar_phase(times: &[f64], index: &[i64], downbeats: &[f64]) -> (u32, i64) {
    if downbeats.len() < 2 {
        return (4, 0);
    }
    // Beat number of the detected beat nearest to each downbeat.
    let numbers: Vec<i64> = downbeats
        .iter()
        .map(|&downbeat| {
            let mut nearest = 0;
            for (i, &time) in times.iter().enumerate() {
                if (time - downbeat).abs() < (times[nearest] - downbeat).abs() {
                    nearest = i;
                }
            }
            index[nearest]
        })
        .collect();
    let gaps: Vec<i64> = numbers
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .filter(|gap| (1..=12).contains(gap))
        .collect();
    let Some((beats_per_bar, votes)) = most_common(gaps.iter().copied()) else {
        return (4, 0);
    };
    if beats_per_bar < 2 || (votes as f64) < 0.6 * gaps.len() as f64 {
        return (4, 0);
    }
    let phase = most_common(
        numbers
            .iter()
            .map(|number| number.rem_euclid(beats_per_bar)),
    )
    .map_or(0, |(phase, _)| phase);
    (beats_per_bar as u32, phase)
}

fn differences(values: &[f64]) -> Vec<f64> {
    values.windows(2).map(|pair| pair[1] - pair[0]).collect()
}

/// A note on the project grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TickNote {
    /// Start in ticks.
    pub position: i64,
    /// Length in ticks.
    pub duration: i64,
    /// MIDI note number.
    pub tone: u8,
}

impl TickNote {
    pub fn new(position: i64, duration: i64, tone: u8) -> Self {
        Self {
            position,
            duration,
            tone,
        }
    }

    /// Tick at which the note ends.
    pub fn end(&self) -> i64 {
        self.position + self.duration
    }
}

/// Place transcribed notes on the grid.
///
/// `quantize` snaps note starts and ends to a note value: 16 means sixteenth notes. Without
/// it, the singer's timing is kept to the tick. `transpose` shifts every note by that many
/// semitones. Notes never overlap in the result, and stay within what OpenUtau's piano roll
/// shows.
pub fn to_tick_notes(
    notes: &[RawNote],
    grid: &Grid,
    quantize: Option<u32>,
    transpose: i32,
) -> Result<Vec<TickNote>, GridError> {
    let step = match quantize {
        Some(value) if value > 0 => 4 * TICKS_PER_BEAT / i64::from(value),
        _ => 1,
    };
    if step < 1 {
        return Err(GridError::QuantizeTooFine);
    }

    let mut ordered = notes.to_vec();
    ordered.sort_by(|a, b| float_order(&a.start, &b.start));
    let mut placed: Vec<TickNote> = Vec::new();
    for note in ordered {
        let mut start = grid.tick(note.start);
        let mut end = grid.tick(note.end);
        if step > 1 {
            start = round_half_even(start as f64 / step as f64) * step;
            end = (round_half_even(end as f64 / step as f64) * step).max(start + step);
        }
        // Halves round up here: a note sung exactly between two keys takes the upper one.
        let tone = ((note.pitch + 0.5).floor() as i64 + i64::from(transpose))
            .clamp(i64::from(MIN_TONE), i64::from(MAX_TONE)) as u8;
        start = start.max(0);
        if let Some(&previous) = placed.last()
            && start < previous.end()
        {
            if start <= previous.position {
                // Snapped onto the same slot as the previous note: keep the earlier one.
                continue;
            }
            let shortened =
                TickNote::new(previous.position, start - previous.position, previous.tone);
            *placed.last_mut().expect("there is a previous note") = shortened;
        }
        if end > start {
            placed.push(TickNote::new(start, end - start, tone));
        }
    }
    Ok(placed)
}

pub const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Scientific pitch name of a MIDI note number: 60 is C4.
pub fn tone_name(tone: i32) -> String {
    format!(
        "{}{}",
        NOTE_NAMES[tone.rem_euclid(12) as usize],
        tone.div_euclid(12) - 1
    )
}
