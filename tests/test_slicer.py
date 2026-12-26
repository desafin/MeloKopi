import numpy as np

from melokopi.slicer import Slicer

RATE = 16000


def tone(seconds, amplitude=0.3, frequency=220.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def test_cuts_at_silences_and_keeps_offsets_exact():
    signal = np.concatenate(
        [silence(0.8), tone(2.0), silence(1.0), tone(3.0), silence(0.6), tone(1.5), silence(1.0)]
    )
    chunks = Slicer(RATE).slice(signal)

    assert len(chunks) == 3
    for chunk in chunks:
        assert not chunk.forced
        # A chunk is a plain view into the source at the offset it reports.
        np.testing.assert_array_equal(
            chunk.samples, signal[chunk.start : chunk.start + chunk.samples.shape[0]]
        )
    starts = [c.start / RATE for c in chunks]
    ends = [(c.start + c.samples.shape[0]) / RATE for c in chunks]
    # Each phrase is found, with at most 100 ms of silence kept on either side.
    for start, end, (true_start, true_end) in zip(
        starts, ends, [(0.8, 2.8), (3.8, 6.8), (7.4, 8.9)], strict=True
    ):
        assert true_start - 0.13 <= start <= true_start + 0.03
        assert true_end - 0.03 <= end <= true_end + 0.13


def test_short_recording_is_one_chunk():
    signal = tone(0.6)
    chunks = Slicer(RATE).slice(signal)
    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].samples.shape == signal.shape


def test_empty_recording():
    assert Slicer(RATE).slice(np.zeros(0, dtype=np.float32)) == []


def test_long_phrase_is_cut_at_its_quietest_point():
    # 50 s without silence, but with a dip in level around 22 s.
    signal = np.concatenate([tone(22.0), tone(0.3, amplitude=0.02), tone(27.7)])
    slicer = Slicer(RATE, max_length=30000)
    chunks = slicer.slice(signal)

    assert len(chunks) == 2
    assert [c.forced for c in chunks] == [False, True]
    assert 22.0 <= chunks[1].start / RATE <= 22.3
    assert chunks[0].start + chunks[0].samples.shape[0] == chunks[1].start
    assert all(c.samples.shape[0] <= 30 * RATE for c in chunks)
    assert sum(c.samples.shape[0] for c in chunks) <= signal.shape[0]


def test_very_long_phrase_is_cut_repeatedly():
    chunks = Slicer(RATE, max_length=10000).slice(tone(47.0))
    assert len(chunks) >= 5
    assert all(c.samples.shape[0] <= 10 * RATE for c in chunks)
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert left.start + left.samples.shape[0] == right.start
        assert right.forced
