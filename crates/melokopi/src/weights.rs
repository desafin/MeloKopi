//! Putting a model together from the weights its authors publish.
//!
//! The license of the Demucs weights is not clear (see `THIRD_PARTY_NOTICES.md`), so MeloKopi
//! does not pass them on. It carries the network without its weights; the weights in it refer
//! to a data file next to it. That file is written here, on the user's computer, from the
//! file the author publishes and a list of which published tensor goes where
//! (`tools/export/pack_demucs.py` writes the network and the list).

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};

use sha2::{Digest, Sha256};

use crate::models::checksum;

/// Why a data file could not be made.
#[derive(Debug)]
pub(crate) enum Problem {
    /// The published file is not what the list expects.
    Weights(String),
    /// The data file could not be written.
    Write(std::io::Error),
}

/// A tensor of a safetensors file.
struct Tensor {
    half: bool,
    shape: Vec<usize>,
    /// Where its values are in the file.
    start: u64,
    bytes: usize,
}

/// A safetensors file starts with the length of its header, which may be up to 100 MB.
const LONGEST_HEADER: u64 = 100_000_000;

/// Write the data file of a network from the published `weights`, a safetensors file, and
/// return its SHA-256 checksum.
///
/// Each line of `layout` names the tensor that comes next in the data file, followed by ` t`
/// if it goes in transposed. The values are written as 32-bit floats.
pub(crate) fn assemble(
    weights: &mut (impl Read + Seek),
    layout: &str,
    out: &mut impl Write,
) -> Result<String, Problem> {
    let tensors = read_header(weights).map_err(Problem::Weights)?;
    let mut digest = Sha256::new();
    for line in layout.lines() {
        let (name, transposed) = match line.strip_suffix(" t") {
            Some(name) => (name, true),
            None => (line, false),
        };
        let values = read_tensor(weights, &tensors, name, transposed)
            .map_err(|reason| Problem::Weights(format!("{name}: {reason}")))?;
        digest.update(&values);
        out.write_all(&values).map_err(Problem::Write)?;
    }
    Ok(checksum(digest))
}

fn read_header(file: &mut (impl Read + Seek)) -> Result<BTreeMap<String, Tensor>, String> {
    let unreadable = |e: std::io::Error| e.to_string();
    let mut length = [0u8; 8];
    file.read_exact(&mut length).map_err(unreadable)?;
    let length = u64::from_le_bytes(length);
    if length > LONGEST_HEADER {
        return Err("it is not a safetensors file".into());
    }
    let mut header = vec![0u8; length as usize];
    file.read_exact(&mut header).map_err(unreadable)?;
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header).map_err(|e| format!("its header is broken: {e}"))?;

    let data = 8 + length;
    let mut tensors = BTreeMap::new();
    for (name, entry) in header {
        if name == "__metadata__" {
            continue;
        }
        let tensor = describe(&entry, data).ok_or_else(|| format!("{name}: broken entry"))?;
        tensors.insert(name, tensor);
    }
    Ok(tensors)
}

/// One entry of the header: `{"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}`,
/// the offsets counted from the end of the header.
fn describe(entry: &serde_json::Value, data: u64) -> Option<Tensor> {
    let half = match entry.get("dtype")?.as_str()? {
        "F16" => true,
        "F32" => false,
        _ => return None,
    };
    let shape = entry
        .get("shape")?
        .as_array()?
        .iter()
        .map(|size| usize::try_from(size.as_u64()?).ok())
        .collect::<Option<Vec<_>>>()?;
    let [start, end] = entry.get("data_offsets")?.as_array()?.as_slice() else {
        return None;
    };
    let (start, end) = (start.as_u64()?, end.as_u64()?);
    let bytes = usize::try_from(end.checked_sub(start)?).ok()?;
    let count = shape
        .iter()
        .try_fold(1usize, |count, &size| count.checked_mul(size))?;
    if count.checked_mul(if half { 2 } else { 4 })? != bytes {
        return None;
    }
    Some(Tensor {
        half,
        shape,
        start: data.checked_add(start)?,
        bytes,
    })
}

/// The values of a tensor as little-endian 32-bit floats.
fn read_tensor(
    file: &mut (impl Read + Seek),
    tensors: &BTreeMap<String, Tensor>,
    name: &str,
    transposed: bool,
) -> Result<Vec<u8>, String> {
    let tensor = tensors.get(name).ok_or("the file does not have it")?;
    let mut stored = vec![0u8; tensor.bytes];
    file.seek(SeekFrom::Start(tensor.start))
        .and_then(|_| file.read_exact(&mut stored))
        .map_err(|e| e.to_string())?;
    let values: Vec<f32> = if tensor.half {
        stored
            .chunks_exact(2)
            .map(|pair| half_to_single(u16::from_le_bytes([pair[0], pair[1]])))
            .collect()
    } else {
        stored
            .chunks_exact(4)
            .map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]))
            .collect()
    };
    let values = if transposed {
        let &[rows, columns] = tensor.shape.as_slice() else {
            return Err("only a matrix can be transposed".into());
        };
        (0..columns)
            .flat_map(|column| (0..rows).map(move |row| row * columns + column))
            .map(|index| values[index])
            .collect()
    } else {
        values
    };
    Ok(values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect())
}

/// The 32-bit float with the value of a 16-bit float.
fn half_to_single(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let fraction = u32::from(bits) & 0x3ff;
    let magnitude = match (exponent, fraction) {
        (0, 0) => 0,
        // Smaller than the smallest normal 16-bit float: the fraction has no leading one in
        // front of it. A 32-bit float reaches that far down with one, so it is shifted up.
        (0, _) => {
            let shift = fraction.leading_zeros() - 21;
            ((113 - shift) << 23) | (((fraction << shift) & 0x3ff) << 13)
        }
        // Infinity, and not-a-number.
        (0x1f, _) => 0x7f80_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;

    use super::*;

    /// A safetensors file with the given tensors: name, type, shape, stored bytes.
    pub(crate) fn safetensors(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".into(),
            serde_json::json!({"klass": "a.Model"}),
        );
        let mut data = Vec::new();
        for (name, dtype, shape, stored) in tensors {
            let start = data.len();
            data.extend_from_slice(stored);
            header.insert(
                (*name).into(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        file
    }

    pub(crate) fn halves(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn singles(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn assembled(file: &[u8], layout: &str) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        match assemble(&mut Cursor::new(file), layout, &mut out) {
            Ok(_) => Ok(out
                .chunks_exact(4)
                .map(|four| f32::from_le_bytes(four.try_into().unwrap()))
                .collect()),
            Err(Problem::Weights(reason)) => Err(reason),
            Err(Problem::Write(error)) => panic!("{error}"),
        }
    }

    // 1, 2, 3, 4, 5, 6 as 16-bit floats.
    const ONE_TO_SIX: [u16; 6] = [0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600];

    #[test]
    fn half_floats_keep_their_value() {
        // The smallest step of a 16-bit float.
        let tiny = 2f32.powi(-24);
        let cases = [
            (0x0000, 0.0),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 1365.0 / 4096.0),
            (0x7bff, 65504.0),
            (0x0400, 1024.0 * tiny), // the smallest normal one
            (0x03ff, 1023.0 * tiny), // the largest below it
            (0x0200, 512.0 * tiny),
            (0x0001, tiny), // the smallest of all
            (0x8001, -tiny),
            (0x7c00, f32::INFINITY),
            (0xfc00, f32::NEG_INFINITY),
        ];
        for (bits, value) in cases {
            assert_eq!(half_to_single(bits), value, "{bits:#06x}");
        }
        assert!(half_to_single(0x8000).is_sign_negative());
        assert!(half_to_single(0x7e00).is_nan());
        // Below the smallest normal float, every step between two neighbours is the same.
        for bits in 1..0x0400u16 {
            let step = half_to_single(bits) - half_to_single(bits - 1);
            assert_eq!(step, tiny, "{bits:#06x}");
        }
    }

    #[test]
    fn tensors_are_written_in_the_order_of_the_layout() {
        let file = safetensors(&[
            ("matrix", "F16", &[2, 3], halves(&ONE_TO_SIX)),
            ("bias", "F32", &[2], singles(&[0.5, -0.25])),
        ]);
        assert_eq!(
            assembled(&file, "bias\nmatrix\n").unwrap(),
            [0.5, -0.25, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        // The rows 1 2 3 and 4 5 6, transposed: the rows 1 4, 2 5 and 3 6.
        assert_eq!(
            assembled(&file, "matrix t\nbias\nbias\n").unwrap(),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 0.5, -0.25, 0.5, -0.25]
        );
    }

    #[test]
    fn the_checksum_is_the_one_of_what_was_written() {
        let file = safetensors(&[("bias", "F32", &[2], singles(&[0.5, -0.25]))]);
        let mut out = Vec::new();
        let found = assemble(&mut Cursor::new(&file), "bias\n", &mut out).unwrap();
        assert_eq!(found, checksum(Sha256::new().chain_update(&out)));
        assert_eq!(found.len(), 64);
    }

    #[test]
    fn weights_that_do_not_fit_the_layout_are_refused() {
        let file = safetensors(&[
            ("matrix", "F16", &[2, 3], halves(&ONE_TO_SIX)),
            ("bias", "F32", &[2], singles(&[0.5, -0.25])),
        ]);
        let reason = assembled(&file, "bias\nmissing\n").unwrap_err();
        assert!(reason.starts_with("missing: "), "{reason}");
        let reason = assembled(&file, "bias t\n").unwrap_err();
        assert!(reason.contains("matrix"), "{reason}");

        // Values that end before they should.
        let cut = &file[..file.len() - 4];
        assert!(assembled(cut, "bias\n").is_err());
        // A size that does not fit the shape, a type MeloKopi does not expect, no file at all.
        let wrong = safetensors(&[("bias", "F32", &[3], singles(&[0.5, -0.25]))]);
        assert!(assembled(&wrong, "bias\n").is_err());
        let wrong = safetensors(&[("bias", "I64", &[1], vec![0; 8])]);
        assert!(assembled(&wrong, "bias\n").is_err());
        assert!(assembled(b"not a safetensors file", "bias\n").is_err());
        assert!(assembled(b"", "bias\n").is_err());
    }
}
