//! Making a model's random numbers repeatable.
//!
//! GAME's segmenter draws random numbers while it places note boundaries. The node that draws
//! them (`RandomUniformLike`) carries no seed, so ONNX Runtime seeds it from the clock and the
//! same recording gives slightly different notes on every run. With a `seed` attribute on the
//! node the numbers, and with them the notes, are the same every time.
//!
//! The model file is not changed on disk: the attribute is added to the bytes in memory just
//! before the model is loaded. An ONNX file is a protocol buffer, and only the handful of
//! fields on the way to the node have to be understood:
//!
//! ```text
//! ModelProto.graph (7) > GraphProto.node (1) > NodeProto.op_type (4), .attribute (5)
//!                                            > AttributeProto.name (1), .f (2), .type (20)
//! ```

/// Operators that draw random numbers and accept a `seed` attribute.
const RANDOM_OPERATORS: [&[u8]; 5] = [
    b"RandomUniformLike",
    b"RandomNormalLike",
    b"RandomUniform",
    b"RandomNormal",
    b"Multinomial",
];

const MODEL_GRAPH: u64 = 7;
const GRAPH_NODE: u64 = 1;
const NODE_OP_TYPE: u64 = 4;
const NODE_ATTRIBUTE: u64 = 5;
const ATTRIBUTE_NAME: u64 = 1;

/// The file is not a protocol buffer MeloKopi can follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the model file is damaged or not an ONNX model")]
pub struct Malformed;

/// One field of a message: its number, and where it and its content lie in the buffer.
struct Field {
    number: u64,
    /// Start of the field, tag included.
    start: usize,
    /// The content of a length-delimited field. Empty for other kinds of field.
    content: std::ops::Range<usize>,
    /// One past the last byte of the field.
    end: usize,
}

fn varint(bytes: &[u8], at: &mut usize) -> Result<u64, Malformed> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at).ok_or(Malformed)?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(Malformed)
}

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value & 0x7f) as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// The fields of the message in `bytes[range]`, in order.
fn fields(bytes: &[u8], range: std::ops::Range<usize>) -> Result<Vec<Field>, Malformed> {
    let mut found = Vec::new();
    let mut at = range.start;
    while at < range.end {
        let start = at;
        let tag = varint(bytes, &mut at)?;
        let mut content = at..at;
        match tag & 7 {
            0 => {
                varint(bytes, &mut at)?;
            }
            1 => at += 8,
            2 => {
                let length = usize::try_from(varint(bytes, &mut at)?).map_err(|_| Malformed)?;
                content = at..at.checked_add(length).ok_or(Malformed)?;
                at = content.end;
            }
            5 => at += 4,
            _ => return Err(Malformed),
        }
        if at > range.end {
            return Err(Malformed);
        }
        found.push(Field {
            number: tag >> 3,
            start,
            content,
            end: at,
        });
    }
    Ok(found)
}

/// A length-delimited field with the given number and content.
fn put_field(out: &mut Vec<u8>, number: u64, content: &[u8]) {
    put_varint(out, number << 3 | 2);
    put_varint(out, content.len() as u64);
    out.extend_from_slice(content);
}

/// The attribute `seed = value`, as an `AttributeProto`.
fn seed_attribute(value: f32) -> Vec<u8> {
    let mut attribute = Vec::new();
    put_field(&mut attribute, ATTRIBUTE_NAME, b"seed");
    attribute.push(2 << 3 | 5); // f: a 32-bit float
    attribute.extend_from_slice(&value.to_le_bytes());
    put_varint(&mut attribute, 20 << 3); // type
    put_varint(&mut attribute, 1); // FLOAT
    attribute
}

/// Give every random node of an ONNX model that has no seed the seed `seed`.
///
/// Returns the model unchanged (as `None`) when there is nothing to seed. Nodes inside
/// sub-graphs (the bodies of `If` and `Loop`) are not looked at.
pub fn seed_random_nodes(model: &[u8], seed: f32) -> Result<Option<Vec<u8>>, Malformed> {
    let top = fields(model, 0..model.len())?;
    let Some(graph) = top.iter().find(|f| f.number == MODEL_GRAPH) else {
        return Ok(None);
    };

    // Rebuild the graph, copying everything but the nodes that get a seed.
    let mut rebuilt = Vec::new();
    let mut copied = graph.content.start;
    let mut changed = false;
    for node in fields(model, graph.content.clone())?
        .iter()
        .filter(|f| f.number == GRAPH_NODE)
    {
        let parts = fields(model, node.content.clone())?;
        let is_random = parts.iter().any(|p| {
            p.number == NODE_OP_TYPE && RANDOM_OPERATORS.contains(&&model[p.content.clone()])
        });
        if !is_random {
            continue;
        }
        let mut has_seed = false;
        for attribute in parts.iter().filter(|p| p.number == NODE_ATTRIBUTE) {
            has_seed |= fields(model, attribute.content.clone())?
                .iter()
                .any(|a| a.number == ATTRIBUTE_NAME && &model[a.content.clone()] == b"seed");
        }
        if has_seed {
            continue;
        }
        let mut content = model[node.content.clone()].to_vec();
        put_field(&mut content, NODE_ATTRIBUTE, &seed_attribute(seed));
        rebuilt.extend_from_slice(&model[copied..node.start]);
        put_field(&mut rebuilt, GRAPH_NODE, &content);
        copied = node.end;
        changed = true;
    }
    if !changed {
        return Ok(None);
    }
    rebuilt.extend_from_slice(&model[copied..graph.content.end]);

    let mut out = Vec::with_capacity(model.len() + 64);
    out.extend_from_slice(&model[..graph.start]);
    put_field(&mut out, MODEL_GRAPH, &rebuilt);
    out.extend_from_slice(&model[graph.end..]);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(op_type: &[u8], attributes: &[&[u8]]) -> Vec<u8> {
        let mut node = Vec::new();
        put_field(&mut node, 1, b"input");
        put_field(&mut node, NODE_OP_TYPE, op_type);
        for attribute in attributes {
            put_field(&mut node, NODE_ATTRIBUTE, attribute);
        }
        node
    }

    fn model(nodes: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        for node in nodes {
            put_field(&mut graph, GRAPH_NODE, node);
        }
        put_field(&mut graph, 2, b"graph name");
        // A large initializer, so that lengths need more than one byte.
        put_field(&mut graph, 5, &[0xab; 70_000]);
        let mut model = vec![1 << 3, 8]; // ir_version = 8
        put_field(&mut model, MODEL_GRAPH, &graph);
        model.extend_from_slice(&[8 << 3 | 2, 2, 8 << 3, 17]); // opset_import { version: 17 }
        model
    }

    /// (op_type, attribute names) of every node.
    fn describe(bytes: &[u8]) -> Vec<(String, Vec<String>)> {
        let text = |r: std::ops::Range<usize>| String::from_utf8(bytes[r].to_vec()).unwrap();
        let top = fields(bytes, 0..bytes.len()).unwrap();
        let graph = top.iter().find(|f| f.number == MODEL_GRAPH).unwrap();
        fields(bytes, graph.content.clone())
            .unwrap()
            .iter()
            .filter(|f| f.number == GRAPH_NODE)
            .map(|node| {
                let parts = fields(bytes, node.content.clone()).unwrap();
                let op = parts.iter().find(|p| p.number == NODE_OP_TYPE).unwrap();
                let names = parts
                    .iter()
                    .filter(|p| p.number == NODE_ATTRIBUTE)
                    .map(|a| {
                        let inner = fields(bytes, a.content.clone()).unwrap();
                        text(
                            inner
                                .iter()
                                .find(|i| i.number == 1)
                                .unwrap()
                                .content
                                .clone(),
                        )
                    })
                    .collect();
                (text(op.content.clone()), names)
            })
            .collect()
    }

    #[test]
    fn random_nodes_get_a_seed_and_nothing_else_changes() {
        let mut dtype = Vec::new();
        put_field(&mut dtype, ATTRIBUTE_NAME, b"dtype");
        let original = model(&[
            node(b"Add", &[]),
            node(b"RandomUniformLike", &[&dtype]),
            node(b"Mul", &[]),
            node(b"RandomNormalLike", &[]),
        ]);
        let seeded = seed_random_nodes(&original, 0.0)
            .unwrap()
            .expect("something to seed");
        assert_eq!(
            describe(&seeded),
            vec![
                ("Add".to_string(), vec![]),
                (
                    "RandomUniformLike".to_string(),
                    vec!["dtype".to_string(), "seed".to_string()]
                ),
                ("Mul".to_string(), vec![]),
                ("RandomNormalLike".to_string(), vec!["seed".to_string()]),
            ]
        );
        // What surrounds the graph is kept, and so is the large initializer inside it.
        assert_eq!(&seeded[..2], &original[..2]);
        assert_eq!(&seeded[seeded.len() - 4..], &original[original.len() - 4..]);
        let attribute = seed_attribute(0.0);
        assert_eq!(seeded.len(), original.len() + 2 * (attribute.len() + 2));
        // Seeding twice changes nothing more.
        assert_eq!(seed_random_nodes(&seeded, 0.0).unwrap(), None);
    }

    #[test]
    fn models_without_random_nodes_are_left_alone() {
        let original = model(&[node(b"Add", &[]), node(b"Relu", &[])]);
        assert_eq!(seed_random_nodes(&original, 0.0).unwrap(), None);
        assert_eq!(seed_random_nodes(&[], 0.0).unwrap(), None);
    }

    #[test]
    fn damaged_files_are_reported() {
        let original = model(&[node(b"RandomUniformLike", &[])]);
        assert_eq!(
            seed_random_nodes(&original[..original.len() / 2], 0.0),
            Err(Malformed)
        );
        assert_eq!(seed_random_nodes(&[0xff; 12], 0.0), Err(Malformed));
    }

    #[test]
    fn the_seed_attribute_is_a_float() {
        // name = "seed", f = 1.5, type = FLOAT
        let mut expected = vec![0x0a, 4, b's', b'e', b'e', b'd', 0x15];
        expected.extend_from_slice(&1.5f32.to_le_bytes());
        expected.extend_from_slice(&[0xa0, 0x01, 0x01]);
        assert_eq!(seed_attribute(1.5), expected);
    }
}
