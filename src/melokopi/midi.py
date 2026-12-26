"""Writing the melody as a standard MIDI file, for editors other than OpenUtau."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import mido

from .timeline import TICKS_PER_BEAT, Grid, TickNote


def write(path: str | Path, notes: Sequence[TickNote], grid: Grid, lyric: str = "la") -> None:
    """Write a single-track MIDI file that uses the same ticks as the .ustx project."""
    midi = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT, charset="utf-8")
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Melody", time=0))
    track.append(
        mido.MetaMessage("time_signature", numerator=grid.beats_per_bar, denominator=4, time=0)
    )

    # (tick, order at the same tick, message); note-offs come before what starts at that tick.
    events: list[tuple[int, int, mido.Message | mido.MetaMessage]] = [
        (tick, 1, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        for tick, bpm in grid.tempos
    ]
    for note in notes:
        events.append((note.position, 2, mido.MetaMessage("lyrics", text=lyric)))
        events.append((note.position, 3, mido.Message("note_on", note=note.tone, velocity=90)))
        events.append((note.end, 0, mido.Message("note_off", note=note.tone, velocity=0)))
    cursor = 0
    for tick, _, message in sorted(events, key=lambda event: event[:2]):
        track.append(message.copy(time=tick - cursor))
        cursor = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.save(str(path))
