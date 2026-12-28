"""Remove what the exporter writes into a graph for debugging.

PyTorch notes for every node where in the Python code it comes from: stack traces with the
paths of the computer that ran the export. They are most of the size of a graph without its
weights, they are not needed to run it, and the paths are nobody else's business.

    uv run --with onnx python tools/export/clean.py build/onnx/beat_this-final0.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def _clear(message) -> None:
    for field in ("metadata_props", "doc_string"):
        message.ClearField(field)


def _clean_graph(graph: onnx.GraphProto) -> None:
    _clear(graph)
    for item in (*graph.input, *graph.output, *graph.value_info, *graph.initializer):
        _clear(item)
    for node in graph.node:
        _clear(node)
        for attribute in node.attribute:
            attribute.ClearField("doc_string")
            if attribute.HasField("g"):
                _clean_graph(attribute.g)
            for subgraph in attribute.graphs:
                _clean_graph(subgraph)


def strip_debug_info(model: onnx.ModelProto) -> None:
    """Remove the notes of the exporter from ``model``; what it computes stays the same."""
    _clear(model)
    _clean_graph(model.graph)
    for function in model.functions:
        _clear(function)
        for node in function.node:
            _clear(node)


def clean_file(path: Path) -> None:
    model = onnx.load(str(path))
    strip_debug_info(model)
    path.write_bytes(model.SerializeToString())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("graph", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.graph:
        before = path.stat().st_size
        clean_file(path)
        print(f"{path}: {before} -> {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
