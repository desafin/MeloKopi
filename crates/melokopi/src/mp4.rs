//! The edit list of an MP4 file.
//!
//! An AAC encoder puts a short lead-in before the music (1024 to 2112 samples, depending on
//! the encoder) and fills up its last block. MP4 files say in an edit list which part of the
//! track is the music. The decoder library does not apply it, so it is read here and the
//! decoded sound is cut accordingly: the first sample is then the first sample of the song,
//! as it is for every other format.
//!
//! Only what is needed to find the edit list is understood:
//!
//! ```text
//! moov > mvhd                the time scale of the edit durations
//!      > trak > edts > elst  the edits
//!             > mdia > mdhd  the time scale of the track
//!                    > hdlr  whether the track is sound
//! ```

use std::io::{Read, Seek, SeekFrom};

/// A `moov` box larger than this is not read. They are a few megabytes at most.
const MOOV_LIMIT: u64 = 256 << 20;

/// The part of a sound track that is to be played.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edit {
    /// Where the music starts, in seconds from the start of the decoded track.
    pub start: f64,
    /// How long the music is, in seconds, if the file says.
    pub duration: Option<f64>,
}

impl Edit {
    /// Cut interleaved samples down to the part that is to be played.
    pub fn apply(&self, samples: &mut Vec<f32>, channels: usize, rate: u32) {
        let frames = samples.len() / channels.max(1);
        let rate = f64::from(rate);
        let skip = ((self.start * rate).round() as usize).min(frames);
        let keep = match self.duration {
            Some(duration) => ((duration * rate).round() as usize).min(frames - skip),
            None => frames - skip,
        };
        samples.truncate((skip + keep) * channels);
        samples.drain(..skip * channels);
    }
}

/// The boxes directly inside `bytes`: their four-letter types and contents.
fn boxes(bytes: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut rest = bytes;
    std::iter::from_fn(move || {
        let header = rest.get(..8)?;
        let size = u32::from_be_bytes(header[..4].try_into().ok()?) as u64;
        let (start, size) = match size {
            0 => (8, rest.len() as u64),
            1 => (16, u64::from_be_bytes(rest.get(8..16)?.try_into().ok()?)),
            size => (8, size),
        };
        let end = usize::try_from(size)
            .ok()
            .filter(|&end| end >= start && end <= rest.len())?;
        let found = (&rest[4..8], &rest[start..end]);
        rest = &rest[end..];
        Some(found)
    })
}

fn find<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(bytes)
        .find(|(found, _)| found == kind)
        .map(|(_, content)| content)
}

fn be_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn be_u64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

/// The time scale (ticks per second) in an `mvhd` or `mdhd` box.
fn time_scale(header: &[u8]) -> Option<u32> {
    // Version 1 has 64-bit creation and modification times before the time scale.
    let at = if *header.first()? == 1 { 20 } else { 12 };
    be_u32(header, at).filter(|&scale| scale > 0)
}

/// The edit of the first sound track in a `moov` box, if it has exactly one.
fn edit_in(moov: &[u8]) -> Option<Edit> {
    let movie_scale = time_scale(find(moov, b"mvhd")?)?;
    let track = boxes(moov)
        .filter(|(kind, _)| kind == b"trak")
        .map(|(_, track)| track)
        .find(|track| {
            let handler = find(track, b"mdia").and_then(|mdia| find(mdia, b"hdlr"));
            handler.and_then(|hdlr| hdlr.get(8..12)) == Some(b"soun")
        })?;
    let track_scale = time_scale(find(find(track, b"mdia")?, b"mdhd")?)?;
    let list = find(find(track, b"edts")?, b"elst")?;

    let long = *list.first()? == 1;
    let count = be_u32(list, 4)? as usize;
    let mut edits = Vec::new();
    for index in 0..count {
        let (duration, media_time) = if long {
            let at = 8 + index * 20;
            (be_u64(list, at)?, be_u64(list, at + 8)? as i64)
        } else {
            let at = 8 + index * 12;
            (
                u64::from(be_u32(list, at)?),
                i64::from(be_u32(list, at + 4)? as i32),
            )
        };
        // A media time of -1 is a pause before the track begins, not a part of it.
        if media_time >= 0 {
            edits.push((duration, media_time));
        }
    }
    let [(duration, media_time)] = edits[..] else {
        return None;
    };
    Some(Edit {
        start: media_time as f64 / f64::from(track_scale),
        duration: (duration > 0).then(|| duration as f64 / f64::from(movie_scale)),
    })
}

/// The edit of the first sound track of an MP4 file. `None` for other files, and for MP4 files
/// that play their track from beginning to end.
pub fn edit(file: &mut (impl Read + Seek)) -> Option<Edit> {
    let length = file.seek(SeekFrom::End(0)).ok()?;
    let mut at = 0u64;
    let mut first = true;
    while at + 8 <= length {
        file.seek(SeekFrom::Start(at)).ok()?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8]).ok()?;
        let (mut start, mut size) = (
            8u64,
            u64::from(u32::from_be_bytes(header[..4].try_into().ok()?)),
        );
        match size {
            0 => size = length - at,
            1 => {
                file.read_exact(&mut header[8..]).ok()?;
                (start, size) = (16, u64::from_be_bytes(header[8..].try_into().ok()?));
            }
            _ => {}
        }
        // An MP4 file begins with a file type box.
        if (first && &header[4..8] != b"ftyp") || size < start || at + size > length {
            return None;
        }
        first = false;
        if &header[4..8] == b"moov" {
            if size > MOOV_LIMIT {
                return None;
            }
            let mut moov = vec![0u8; (size - start) as usize];
            file.read_exact(&mut moov).ok()?;
            return edit_in(&moov);
        }
        at += size;
    }
    None
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn boxed(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
        let mut out = ((content.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(content);
        out
    }

    /// An `mvhd` or `mdhd` box of version 0 with this time scale.
    fn header(kind: &[u8; 4], scale: u32) -> Vec<u8> {
        let mut content = vec![0u8; 12];
        content.extend_from_slice(&scale.to_be_bytes());
        content.extend_from_slice(&[0u8; 4]);
        boxed(kind, &content)
    }

    fn track(handler: &[u8; 4], scale: u32, edits: &[(u32, i32)]) -> Vec<u8> {
        let mut hdlr = vec![0u8; 8];
        hdlr.extend_from_slice(handler);
        let mdia = [header(b"mdhd", scale), boxed(b"hdlr", &hdlr)].concat();
        let mut elst = vec![0u8; 4];
        elst.extend_from_slice(&(edits.len() as u32).to_be_bytes());
        for (duration, media_time) in edits {
            elst.extend_from_slice(&duration.to_be_bytes());
            elst.extend_from_slice(&media_time.to_be_bytes());
            elst.extend_from_slice(&[0, 1, 0, 0]);
        }
        let edts = boxed(b"edts", &boxed(b"elst", &elst));
        boxed(b"trak", &[edts, boxed(b"mdia", &mdia)].concat())
    }

    fn file(tracks: &[Vec<u8>]) -> Cursor<Vec<u8>> {
        let moov = [header(b"mvhd", 1000), tracks.concat()].concat();
        Cursor::new(
            [
                boxed(b"ftyp", b"M4A \0\0\0\0"),
                boxed(b"mdat", &[7u8; 100]),
                boxed(b"moov", &moov),
            ]
            .concat(),
        )
    }

    #[test]
    fn the_edit_of_the_sound_track_is_found() {
        // A video track first, then sound: 1024 samples of lead-in, 30 seconds of music.
        let mut mp4 = file(&[
            track(b"vide", 90000, &[(30000, 0)]),
            track(b"soun", 44100, &[(30000, 1024)]),
        ]);
        let found = edit(&mut mp4).expect("an edit");
        assert_eq!(
            found,
            Edit {
                start: 1024.0 / 44100.0,
                duration: Some(30.0)
            }
        );
    }

    #[test]
    fn a_pause_before_the_track_is_not_an_edit() {
        let mut mp4 = file(&[track(b"soun", 48000, &[(500, -1), (2000, 2112)])]);
        let found = edit(&mut mp4).expect("an edit");
        assert_eq!(
            found,
            Edit {
                start: 2112.0 / 48000.0,
                duration: Some(2.0)
            }
        );
    }

    #[test]
    fn files_without_one_clear_edit_are_played_whole() {
        assert_eq!(edit(&mut file(&[track(b"soun", 44100, &[])])), None);
        assert_eq!(
            edit(&mut file(&[track(
                b"soun",
                44100,
                &[(1000, 0), (1000, 88200)]
            )])),
            None
        );
        assert_eq!(
            edit(&mut file(&[track(b"vide", 90000, &[(1000, 0)])])),
            None
        );
        assert_eq!(
            edit(&mut Cursor::new(b"RIFF\0\0\0\0WAVEfmt ".to_vec())),
            None
        );
        assert_eq!(edit(&mut Cursor::new(Vec::new())), None);
        // A file that ends in the middle of a box.
        let whole = file(&[track(b"soun", 44100, &[(1000, 1024)])]).into_inner();
        assert_eq!(
            edit(&mut Cursor::new(whole[..whole.len() - 10].to_vec())),
            None
        );
    }

    #[test]
    fn samples_are_cut_to_the_edit() {
        let mut samples: Vec<f32> = (0..20).map(|v| v as f32).collect();
        // Stereo at 10 Hz: skip 0.2 s (2 frames), keep 0.5 s (5 frames).
        Edit {
            start: 0.2,
            duration: Some(0.5),
        }
        .apply(&mut samples, 2, 10);
        assert_eq!(samples, (4..14).map(|v| v as f32).collect::<Vec<_>>());

        let mut samples: Vec<f32> = (0..10).map(|v| v as f32).collect();
        Edit {
            start: 0.3,
            duration: None,
        }
        .apply(&mut samples, 1, 10);
        assert_eq!(samples, (3..10).map(|v| v as f32).collect::<Vec<_>>());

        // An edit that claims more than was decoded keeps what there is.
        let mut samples: Vec<f32> = (0..10).map(|v| v as f32).collect();
        Edit {
            start: 0.5,
            duration: Some(60.0),
        }
        .apply(&mut samples, 1, 10);
        assert_eq!(samples, (5..10).map(|v| v as f32).collect::<Vec<_>>());
        let mut samples: Vec<f32> = (0..10).map(|v| v as f32).collect();
        Edit {
            start: 9.0,
            duration: None,
        }
        .apply(&mut samples, 1, 10);
        assert!(samples.is_empty());
    }
}
