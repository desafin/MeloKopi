"""Small pieces that need no model weights."""

import shutil
import zipfile

import numpy as np
import pytest

from melokopi import audio, cli, models
from melokopi.game import RawNote, _append_chunk_notes, drop_faint_notes
from melokopi.pipeline import _safe_name
from melokopi.slicer import Chunk

RATE = 1000  # an easy sample rate for arithmetic: one sample per millisecond


def chunk(start_seconds, forced=False):
    return Chunk(start=int(start_seconds * RATE), samples=np.zeros(1, np.float32), forced=forced)


def test_chunk_notes_are_placed_after_rests():
    notes: list[RawNote] = []
    result = [(0.25, 0.0, False), (0.5, 60.2, True), (0.1, 0.0, False), (0.4, 62.0, True)]
    _append_chunk_notes(notes, chunk(10.0), result, RATE)
    assert notes == [RawNote(10.25, 10.75, 60.2), RawNote(10.85, 11.25, 62.0)]


def test_held_note_across_a_forced_cut_is_rejoined():
    notes: list[RawNote] = []
    _append_chunk_notes(notes, chunk(0.0), [(1.0, 64.0, True), (3.0, 67.2, True)], RATE)
    _append_chunk_notes(notes, chunk(4.0, forced=True), [(1.0, 66.8, True), (1, 60, True)], RATE)
    assert len(notes) == 3
    assert (notes[1].start, notes[1].end) == (1.0, 5.0)
    assert notes[1].pitch == pytest.approx(67.1)  # 3 s at 67.2 and 1 s at 66.8
    assert notes[2] == RawNote(5.0, 6.0, 60)


def test_notes_are_not_joined_without_a_forced_cut_or_across_pitches():
    notes: list[RawNote] = []
    _append_chunk_notes(notes, chunk(0.0), [(1.0, 64.0, True)], RATE)
    _append_chunk_notes(notes, chunk(1.0, forced=False), [(1.0, 64.0, True)], RATE)
    _append_chunk_notes(notes, chunk(2.0, forced=True), [(1.0, 67.0, True)], RATE)
    _append_chunk_notes(notes, chunk(3.0, forced=True), [(0.5, 0, False), (1.0, 67.0, True)], RATE)
    assert len(notes) == 4


def test_model_archive_cannot_write_outside_its_folder(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escaped.txt", "x")
    target = tmp_path / "unpacked"
    target.mkdir()
    with pytest.raises(models.ModelError, match="Unsafe path"):
        models._extract(archive, target)
    assert not (tmp_path / "escaped.txt").exists()


def test_model_root_is_found_inside_a_nested_folder(tmp_path):
    nested = tmp_path / "GAME-1.0.3-small-onnx"
    nested.mkdir()
    assert models._find_model_root(tmp_path) is None
    for name in models.GAME_FILES:
        (nested / name).write_text("x")
    assert models._find_model_root(tmp_path) == nested


def test_cache_dir_honours_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("MELOKOPI_CACHE", str(tmp_path / "mine"))
    assert models.cache_dir() == tmp_path / "mine"
    monkeypatch.delenv("MELOKOPI_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert models.cache_dir() == tmp_path / "xdg" / "melokopi"


def test_unknown_model_size():
    with pytest.raises(models.ModelError, match="Unknown GAME model"):
        models.ensure_game_model("gigantic")


def test_safe_name():
    assert _safe_name("AC/DC: Back?") == "AC_DC_ Back_"
    assert _safe_name("노래 제목") == "노래 제목"
    assert _safe_name("...") == "song"


def test_cli_defaults_and_options():
    args = cli.build_parser().parse_args(["song.mp3"])
    assert (args.language, args.model, args.separate, args.quantize) == (None, "medium", True, None)
    args = cli.build_parser().parse_args(
        ["a.wav", "-l", "ko", "--bpm", "96.5", "--quantize", "16", "--no-separate", "--midi"]
    )
    assert (args.language, args.bpm, args.quantize, args.separate, args.midi) == (
        "ko", 96.5, 16, False, True,
    )  # fmt: skip
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["a.wav", "--bpm", "5"])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_decode_round_trip(tmp_path):
    t = np.arange(22050) / 22050
    mono = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "tone.wav"
    audio.write_wav(path, mono, 22050)

    decoded = audio.decode(path, 44100)
    assert decoded.shape == (2, 44100)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded[0], decoded[1])
    assert 0.45 < np.abs(decoded).max() < 0.55
    assert audio.to_mono(decoded).shape == (44100,)


def test_decode_reports_missing_and_broken_files(tmp_path):
    with pytest.raises(audio.AudioError, match="not found"):
        audio.decode(tmp_path / "nope.mp3")
    if shutil.which("ffmpeg"):
        broken = tmp_path / "broken.mp3"
        broken.write_bytes(b"this is not audio")
        with pytest.raises(audio.AudioError, match="could not decode"):
            audio.decode(broken)


def test_level_is_normalized_without_clipping():
    t = np.arange(44100) / 44100
    voice = (0.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # a very quiet recording
    louder = audio.normalize_level(voice)
    assert np.abs(louder).max() == pytest.approx(0.8, rel=0.01)
    np.testing.assert_allclose(louder, voice * 40, rtol=0.01, atol=1e-6)  # nothing but a gain

    click = voice.copy()
    click[100] = 0.9  # one loud click must not be pushed past full scale
    with_click = audio.normalize_level(click)
    assert np.abs(with_click).max() <= 1.0
    assert np.abs(with_click[1000:]).max() < 0.03  # so the gain is limited by the click

    silence = np.zeros(1000, dtype=np.float32)
    assert audio.normalize_level(silence) is silence


def test_faint_notes_are_dropped_as_leakage():
    rate = 8000
    t = np.arange(rate * 12) / rate
    mono = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    mono[: rate * 2] *= 0.3  # a softly sung opening, 10 dB down: still singing
    mono[rate * 10 :] *= 0.03  # 30 dB down: what is left of the band after the singer stops
    notes = [RawNote(float(i), i + 0.9, 60.0) for i in range(12)]

    kept, dropped = drop_faint_notes(notes, mono, rate)
    assert dropped == 2
    assert kept == notes[:10]

    few = notes[8:]  # too few notes to know what is typical: nothing is dropped
    assert drop_faint_notes(few, mono, rate) == (few, 0)
