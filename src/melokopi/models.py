"""Downloading and caching model weights.

No weights ship with MeloKopi. They are fetched from their original publishers the first time
they are needed, because their licenses differ from MeloKopi's own (see
THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import __version__


class ModelError(RuntimeError):
    """A model could not be downloaded or is not usable."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    size_mb: int
    license: str
    source: str


_GAME_RELEASE = "https://github.com/openvpi/GAME/releases/download/v1.0.3"
_GAME_LICENSE = "CC BY-NC-SA 4.0 (non-commercial use only)"

#: GAME 1.0.3 ONNX models. The checksums are the ones GitHub reports for the release assets.
GAME_MODELS: dict[str, ModelSpec] = {
    "small": ModelSpec(
        name="game-1.0.3-small",
        url=f"{_GAME_RELEASE}/GAME-1.0.3-small-onnx.zip",
        sha256="00ba0c64115b6b874d9ea4afd3e6cf822abda2a04e52569233b0a044fd40e4e8",
        size_mb=43,
        license=_GAME_LICENSE,
        source="https://github.com/openvpi/GAME",
    ),
    "medium": ModelSpec(
        name="game-1.0.3-medium",
        url=f"{_GAME_RELEASE}/GAME-1.0.3-medium-onnx.zip",
        sha256="5b7a21e64c6310efac399f5d12838fffa70565be162436b5a4a65f290721e7d8",
        size_mb=171,
        license=_GAME_LICENSE,
        source="https://github.com/openvpi/GAME",
    ),
    "large": ModelSpec(
        name="game-1.0.3-large",
        url=f"{_GAME_RELEASE}/GAME-1.0.3-large-onnx.zip",
        sha256="8a5480539fe7d995800dc0efe149b83a1cd4f4e4a36aa2a1f7665f1765dcac08",
        size_mb=344,
        license=_GAME_LICENSE,
        source="https://github.com/openvpi/GAME",
    ),
}

GAME_FILES = ("config.json", "encoder.onnx", "segmenter.onnx", "estimator.onnx", "bd2dur.onnx")


def cache_dir() -> Path:
    """Directory where downloaded models are kept."""
    override = os.environ.get("MELOKOPI_CACHE")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "melokopi"


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _download(spec: ModelSpec, target: Path) -> None:
    """Stream ``spec.url`` into ``target`` and verify its checksum."""
    request = urllib.request.Request(spec.url, headers={"User-Agent": f"melokopi/{__version__}"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            next_report = 0.1
            while block := response.read(1 << 20):
                out.write(block)
                digest.update(block)
                done += len(block)
                if total and done / total >= next_report:
                    _log(f"  {done / total:4.0%}")
                    next_report += 0.1
    except OSError as error:
        raise ModelError(f"Could not download {spec.url}: {error}") from error
    if digest.hexdigest() != spec.sha256:
        raise ModelError(
            f"Checksum mismatch for {spec.url}. The download was discarded; try again, and if it "
            "keeps failing the published file may have changed."
        )


def _extract(archive: Path, destination: Path) -> None:
    """Extract a zip archive, refusing entries that would land outside ``destination``."""
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            resolved = (root / member.filename).resolve()
            if resolved != root and root not in resolved.parents:
                raise ModelError(f"Unsafe path in model archive: {member.filename}")
        bundle.extractall(root)


def _find_model_root(directory: Path) -> Path | None:
    """The folder inside ``directory`` that holds all GAME files, if any."""
    candidates = [directory, *sorted(p for p in directory.rglob("*") if p.is_dir())]
    for candidate in candidates:
        if all((candidate / name).is_file() for name in GAME_FILES):
            return candidate
    return None


def ensure_game_model(size: str = "medium") -> Path:
    """Return the directory of a GAME ONNX model, downloading it on first use."""
    if size not in GAME_MODELS:
        raise ModelError(f"Unknown GAME model '{size}'. Choose one of: {', '.join(GAME_MODELS)}")
    spec = GAME_MODELS[size]
    models_dir = cache_dir() / "models"
    final = models_dir / spec.name
    if (root := _find_model_root(final) if final.is_dir() else None) is not None:
        return root

    models_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading the GAME {size} note model ({spec.size_mb} MB) from {spec.source}")
    _log(f"  The model files are licensed {spec.license}.")
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".download-") as scratch:
        archive = Path(scratch) / "model.zip"
        _download(spec, archive)
        unpacked = Path(scratch) / "unpacked"
        unpacked.mkdir()
        _extract(archive, unpacked)
        root = _find_model_root(unpacked)
        if root is None:
            raise ModelError(f"The archive from {spec.url} does not contain a GAME ONNX model")
        if final.exists():
            shutil.rmtree(final)
        shutil.move(str(root), str(final))
    return final
