"""Take the weights out of the exported Demucs graph, so that MeloKopi can ship the graph and
fetch the weights from where their author publishes them.

The license of the Demucs weights is not clear (see THIRD_PARTY_NOTICES.md), so MeloKopi does
not pass them on. Every weight in the file ``export_demucs.py`` writes is a tensor of the
published ``955717e8.safetensors``, as it is or transposed. This script replaces them by
references to a data file next to the graph and writes down which published tensor goes where:

    crates/melokopi/assets/htdemucs.onnx     the graph; its weights point into htdemucs.data
    crates/melokopi/assets/htdemucs.layout   one line per weight, in the order of the data file:
                                             the name of the published tensor, and "t" if it
                                             is transposed

MeloKopi writes ``htdemucs.data`` on the user's computer from the published weights and this
list (``crates/melokopi/src/weights.rs``). The script puts the model together the same way,
checks that it is the exported one bit for bit, and prints the checksums MeloKopi pins.

    uv run --with onnx python tools/export/pack_demucs.py build/onnx/htdemucs.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnx import numpy_helper

REPOSITORY = "adefossez/HTDemucs"
REVISION = "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003"
WEIGHTS = "955717e8.safetensors"
DATA = "htdemucs.data"
ASSETS = Path(__file__).resolve().parents[2] / "crates" / "melokopi" / "assets"


def read_published(path: Path) -> dict[str, np.ndarray]:
    """The tensors of a safetensors file, as 32-bit floats."""
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
        data = file.read()
    header.pop("__metadata__", None)
    tensors = {}
    for name, entry in header.items():
        if entry["dtype"] != "F16":
            raise SystemExit(f"{name}: expected 16-bit floats, found {entry['dtype']}")
        start, end = entry["data_offsets"]
        values = np.frombuffer(data[start:end], dtype="<f2").astype("<f4")
        tensors[name] = values.reshape(entry["shape"])
    return tensors


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").tobytes()


def pack(model: onnx.ModelProto, published: dict[str, np.ndarray]) -> tuple[list[str], bytes]:
    """Replace the weights of ``model`` by references into the data file. Returns the layout
    lines and the data file."""
    known: dict[bytes, tuple[str, bool]] = {}
    for name, values in published.items():
        known.setdefault(content(values), (name, False))
    for name, values in published.items():
        if values.ndim == 2:
            known.setdefault(content(values.T), (name, True))

    layout, data, used = [], bytearray(), set()
    for tensor in model.graph.initializer:
        if tensor.data_type != onnx.TensorProto.FLOAT or not tensor.raw_data:
            continue
        match = known.get(tensor.raw_data)
        if match is None:
            continue
        name, transposed = match
        used.add(name)
        layout.append(f"{name} t" if transposed else name)
        offset, length = len(data), len(tensor.raw_data)
        data += tensor.raw_data
        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        for key, value in (("location", DATA), ("offset", offset), ("length", length)):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, str(value)

    unused = sorted(set(published) - used)
    if unused:
        raise SystemExit(f"published tensors that the graph does not use: {unused}")
    return layout, bytes(data)


def assemble(published: dict[str, np.ndarray], layout: list[str]) -> bytes:
    """The data file as MeloKopi writes it."""
    data = bytearray()
    for line in layout:
        name, _, flag = line.partition(" ")
        values = published[name]
        data += content(values.T if flag == "t" else values)
    return bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exported", type=Path, help="the file export_demucs.py wrote")
    parser.add_argument("--out", type=Path, default=ASSETS, help="where to write the graph")
    args = parser.parse_args()

    weights = Path(hf_hub_download(REPOSITORY, WEIGHTS, revision=REVISION))
    published = read_published(weights)
    model = onnx.load(str(args.exported))
    original = {t.name: numpy_helper.to_array(t).copy() for t in model.graph.initializer}

    layout, data = pack(model, published)
    left = [t for t in model.graph.initializer if t.data_location != onnx.TensorProto.EXTERNAL]
    left_bytes = sum(original[t.name].nbytes for t in left)
    print(f"{len(layout)} weights taken out, {len(data)} bytes")
    print(f"{len(left)} constants stay in the graph, {left_bytes} bytes; the largest:")
    for tensor in sorted(left, key=lambda t: -original[t.name].nbytes)[:8]:
        values = original[tensor.name]
        print(f"    {tensor.name}  {values.dtype}{list(values.shape)}")

    if assemble(published, layout) != data:
        raise SystemExit("putting the data file together gives something else")

    args.out.mkdir(parents=True, exist_ok=True)
    graph = args.out / "htdemucs.onnx"
    graph.write_bytes(model.SerializeToString())
    (args.out / "htdemucs.layout").write_text("".join(f"{line}\n" for line in layout))

    # The packed model, put back together, is the exported one: same weights, same answers.
    (args.out / DATA).write_bytes(data)
    try:
        packed = onnx.load(str(graph))
        for tensor in packed.graph.initializer:
            if not np.array_equal(
                numpy_helper.to_array(tensor, str(args.out)), original[tensor.name]
            ):
                raise SystemExit(f"{tensor.name} differs from the exported model")
        rng = np.random.default_rng(0)
        feeds = {
            i.name: rng.standard_normal([d.dim_value for d in i.type.tensor_type.shape.dim]).astype(
                np.float32
            )
            for i in packed.graph.input
        }
        answers = [
            ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feeds)
            for path in (args.exported, graph)
        ]
        for before, after in zip(*answers, strict=True):
            if not np.array_equal(before, after):
                raise SystemExit("the packed model answers differently")
    finally:
        (args.out / DATA).unlink()

    print(f"graph    {graph}  {graph.stat().st_size} bytes")
    print(f"weights  {REPOSITORY}@{REVISION}/{WEIGHTS}")
    print(f"         {weights.stat().st_size} bytes, sha256 {sha256(weights.read_bytes())}")
    print(f"data     {len(data)} bytes, sha256 {sha256(data)}")


if __name__ == "__main__":
    main()
