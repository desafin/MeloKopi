"""The files MeloKopi writes: .ustx and .mid."""

import mido
import numpy as np
from ruamel.yaml import YAML

from melokopi import midi, ustx
from melokopi.timeline import Grid, TickNote, fit_grid

GRID = Grid(bpm=128.0, origin=-0.5, beats_per_bar=4)
NOTES = [TickNote(1920, 240, 64), TickNote(2160, 480, 66), TickNote(4000, 100, 59)]


def load(text):
    return YAML(typ="safe").load(text)


def test_ustx_has_the_fields_openutau_reads():
    waves = [
        ustx.WaveTrack("Instrumental", "instrumental.wav", 200_000.0),
        ustx.WaveTrack("Original vocal (reference)", "vocals.wav", 200_000.0, muted=True),
    ]
    doc = load(ustx.dumps(ustx.Project("My Song", GRID, NOTES, "ら", waves)))

    assert doc["name"] == "My Song"
    assert doc["ustx_version"] == "0.6"  # a string, not the number 0.6
    assert doc["resolution"] == 480
    assert doc["tempos"] == [{"position": 0, "bpm": 128.0}]
    assert doc["time_signatures"] == [{"bar_position": 0, "beat_per_bar": 4, "beat_unit": 4}]

    assert [t["track_name"] for t in doc["tracks"]] == [
        "Vocal", "Instrumental", "Original vocal (reference)",
    ]  # fmt: skip
    assert [t["mute"] for t in doc["tracks"]] == [False, False, True]
    assert "singer" not in doc["tracks"][0]  # left for the user to choose

    (part,) = doc["voice_parts"]
    assert part["track_no"] == 0 and part["position"] == 0
    assert part["duration"] == 3 * 1920  # whole bars covering the last note (ends at 4100)
    assert [(n["position"], n["duration"], n["tone"]) for n in part["notes"]] == [
        (1920, 240, 64), (2160, 480, 66), (4000, 100, 59),
    ]  # fmt: skip
    for note in part["notes"]:
        assert note["lyric"] == "ら"
        assert note["pitch"]["snap_first"] is True
        assert [p["shape"] for p in note["pitch"]["data"]] == ["io", "io"]
        assert set(note["vibrato"]) == {
            "length", "period", "depth", "in", "out", "shift", "drift", "vol_link",
        }  # fmt: skip

    assert [w["track_no"] for w in doc["wave_parts"]] == [1, 2]
    for wave in doc["wave_parts"]:
        # The audio starts where time zero of the recording falls on the grid.
        assert wave["position"] == GRID.audio_start_tick == 512
        assert wave["file_duration_ms"] == 200_000.0
    assert doc["wave_parts"][0]["relative_path"] == "instrumental.wav"


def test_ustx_survives_awkward_text():
    name = 'Song: "quoted" #1 - [live]'
    for lyric in ["+", "no", "null", "1", "a: b", "- x", "'", '"', "\\", "라"]:
        doc = load(ustx.dumps(ustx.Project(name, GRID, NOTES[:1], lyric)))
        assert doc["name"] == name
        assert doc["voice_parts"][0]["notes"][0]["lyric"] == lyric


def test_ustx_without_notes_is_still_a_project():
    doc = load(ustx.dumps(ustx.Project("Empty", Grid(bpm=120.0, beats_per_bar=3), [])))
    assert doc["voice_parts"][0]["notes"] == []
    assert doc["voice_parts"][0]["duration"] == 3 * 480
    assert doc["wave_parts"] == []


def test_ustx_file_is_utf8(tmp_path):
    path = tmp_path / "노래.ustx"
    ustx.write(path, ustx.Project("노래", GRID, NOTES, "라"))
    assert "라" in path.read_text(encoding="utf-8")


def test_midi_uses_the_same_ticks(tmp_path):
    path = tmp_path / "melody.mid"
    midi.write(path, NOTES, GRID, "la")

    song = mido.MidiFile(str(path))
    assert song.ticks_per_beat == 480
    now = 0
    started = {}
    notes = []
    tempo = None
    for message in song.tracks[0]:
        now += message.time
        if message.type == "set_tempo":
            tempo = message.tempo
        elif message.type == "note_on":
            started[message.note] = now
        elif message.type == "note_off":
            begin = started.pop(message.note)
            notes.append(TickNote(begin, now - begin, message.note))
    assert notes == NOTES
    assert mido.tempo2bpm(tempo) == 128.0
    assert sum(1 for m in song.tracks[0] if m.type == "lyrics") == len(NOTES)


def test_tempo_changes_reach_both_files(tmp_path):
    grid = Grid(bpm=100.0, changes=((1920, 96.5), (3840, 104.25)))
    doc = load(ustx.dumps(ustx.Project("Rubato", grid, NOTES)))
    assert doc["tempos"] == [
        {"position": 0, "bpm": 100.0},
        {"position": 1920, "bpm": 96.5},
        {"position": 3840, "bpm": 104.25},
    ]
    assert doc["bpm"] == 100.0

    path = tmp_path / "rubato.mid"
    midi.write(path, NOTES, grid)
    now = 0
    tempos = []
    for message in mido.MidiFile(str(path)).tracks[0]:
        now += message.time
        if message.type == "set_tempo":
            tempos.append((now, round(mido.tempo2bpm(message.tempo), 2)))
    assert tempos == [(0, 100.0), (1920, 96.5), (3840, 104.25)]


def test_grids_fitted_from_numpy_beats_can_be_written(tmp_path):
    """Beat trackers return numpy arrays; nothing numpy-typed may reach the writers."""
    steady = 0.3 + 0.5 * np.arange(64)
    wandering = 0.4 + np.concatenate(([0.0], np.cumsum(60.0 / np.linspace(72.0, 66.0, 199))))
    for beats in (steady, wandering):
        fit = fit_grid(beats, beats[::4])
        grid = fit.grid
        assert type(grid.bpm) is float and type(grid.origin) is float
        assert all(type(t) is int and type(b) is float for t, b in grid.tempos)
        doc = load(ustx.dumps(ustx.Project("Song", grid, NOTES)))
        assert len(doc["tempos"]) == len(grid.tempos)
        midi.write(tmp_path / "song.mid", NOTES, grid)
