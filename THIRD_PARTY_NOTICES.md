# Third-party notices

MeloKopi's own code is released under the MIT License (see `LICENSE`). It builds on the work
listed here. Three things have separate terms and are worth reading before you use MeloKopi
for anything beyond a hobby:

1. **Model weights are not part of this repository or of the programs.** They are downloaded
   the first time they are needed, and several are licensed for non-commercial use only.
2. **Songs are someone's copyrighted work.** A melody extracted from a song, as notes, MIDI or
   a `.ustx` project, is derived from that song.
3. **Voicebanks have their own terms of use**, set by whoever made each voice.

## Model weights downloaded at run time

| Model | Used for | Downloaded from | Terms |
| --- | --- | --- | --- |
| GAME 1.0.3 (ONNX, small/medium/large) | Turning the vocal into notes | <https://github.com/openvpi/GAME/releases/tag/v1.0.3> | **CC BY-NC-SA 4.0**. The release notes state: "The model files apply CC BY-NC-SA 4.0 license." Non-commercial use only. |
| Demucs `htdemucs` | Separating vocals from accompaniment | <https://huggingface.co/adefossez/HTDemucs>, where the author of Demucs publishes the weights (`955717e8.safetensors`). MeloKopi does not pass these weights on: each user's copy of the program fetches them from there | **Unclear.** The Demucs README states: "The license of the weights is not clear: MusDB contains some data that were only usable for research purpose. I sadly cannot help granting a license, both coming from Meta custom data, or from the original MusDB data." Do not assume commercial use is allowed. |
| Beat This! `final0`, converted to ONNX | Finding beats and downbeats | The `models-v1` release of <https://github.com/desafin/MeloKopi>. Converted by `tools/export/export_beat_this.py` from the checkpoint the `beat_this` package fetches (<https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp>) | **MIT.** The project README states: "The code and the published model weights are released under the MIT license." It adds: "some of the training files are fully copyrighted or under limited Creative Commons licenses, and it is up to the user to assess whether this may impact their use case." |

The converted Beat This! file holds the original weights unchanged, in the ONNX format,
together with the network they belong to. It is passed on under the MIT license of Beat This!
printed below.

The programs contain the network of Demucs without its weights
(`crates/melokopi/assets/htdemucs.onnx`, made by `tools/export/export_demucs.py` and
`tools/export/pack_demucs.py` from the code of Demucs). On first use they fetch the published
weights and write them, unchanged but as 32-bit numbers, into a file next to the network.
`pack_demucs.py` checks that the model put together this way is the exported one bit for bit,
and the export scripts compare the output of both models with the originals.

MeloKopi verifies the SHA-256 checksum of every file it downloads: of the GAME archives
against the values GitHub reports for the release assets, of the Demucs weights against the
value Hugging Face reports for the file, of the converted Beat This! model against the value
of the file the script produced.

## Code adapted into MeloKopi

### Audio Slicer (`crates/melokopi-core/src/slicer.rs`, `src/melokopi/slicer.py`)

The silence detection is adapted from `slicer2.py` of
[openvpi/audio-slicer](https://github.com/openvpi/audio-slicer), in the form shipped with
[openvpi/GAME](https://github.com/openvpi/GAME) (`inference/slicer2.py`).

```
MIT License

Copyright (c) 2022 Team OpenVPI
Copyright (c) 2026 Team OpenVPI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Demucs (`crates/melokopi/src/separate.rs`, `crates/melokopi/src/dsp.rs`, `crates/melokopi/assets/`, `tools/export/`)

The network of [Demucs](https://github.com/adefossez/demucs) is run from an ONNX file, which
the programs carry without the weights (`crates/melokopi/assets/htdemucs.onnx`). What
surrounds it in Demucs is written again for MeloKopi after `demucs/htdemucs.py`,
`demucs/spec.py` and `demucs/apply.py`: the spectrogram and its inverse, and the splitting of
a song into overlapping segments. `tools/export/export_demucs.py` contains the middle part of
`HTDemucs.forward` so that it can be exported.

```
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.
```

### Beat This! (`crates/melokopi/src/tempo.rs`, `crates/melokopi/src/dsp.rs`, `tools/export/`)

The network of [Beat This!](https://github.com/CPJKU/beat_this) is run from an ONNX file. The
spectrogram, the splitting into chunks and the picking of beats from the network's output are
written again for MeloKopi after `beat_this/preprocessing.py`, `beat_this/inference.py` and
`beat_this/model/postprocessor.py`.

```
MIT License

Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
```

Both licenses continue with the same text as the MIT license printed above.

## Work MeloKopi follows without copying code

- **GAME** (MIT, Copyright (c) 2026 Team OpenVPI). `crates/melokopi/src/game.rs` implements
  the ONNX inference workflow described in GAME's `ONNX.md`.
- **OpenUtau** (MIT, Copyright (c) 2014 StAkira). The order of the GAME inference steps follows
  `OpenUtau.Core/Analysis/GameOnnxBackend.cs`, and the `.ustx` writer follows the format notes
  in the OpenUtau wiki and the classes in `OpenUtau.Core/Ustx`. OpenUtau itself is not bundled;
  install it from <https://github.com/openutau/OpenUtau>.
- **The SoX Resampler library** (soxr, LGPL-2.1-or-later). No code of it is used. The low-pass
  filter of MeloKopi's own resampler (`crates/melokopi/src/resample.rs`) is designed to have
  the frequency response measured from soxr, because the models were trained on recordings
  resampled with it.

## Libraries built into the programs

The programs `melokopi` and `melokopi-gui` contain these libraries. `cargo tree` lists all of
them, including the smaller ones they depend on.

| Library | License |
| --- | --- |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime), as built by [pyke](https://github.com/pykeio/ort) | MIT |
| [ort](https://github.com/pykeio/ort) | MIT or Apache-2.0 |
| [Symphonia](https://github.com/pdeljanov/Symphonia) (audio decoders) | MPL-2.0; used unmodified, source at the link |
| [RustFFT](https://github.com/ejmahler/RustFFT), [RealFFT](https://github.com/HEnquist/realfft) | MIT or Apache-2.0; MIT |
| [hound](https://github.com/ruuda/hound) | Apache-2.0 |
| [ureq](https://github.com/algesten/ureq), [rustls](https://github.com/rustls/rustls) | MIT or Apache-2.0; Apache-2.0, ISC or MIT |
| [aws-lc-rs](https://github.com/aws/aws-lc-rs) with AWS-LC | ISC, Apache-2.0, and the licenses of the code AWS-LC includes (OpenSSL, BoringSSL) |
| [zip](https://github.com/zip-rs/zip2), [sha2](https://github.com/RustCrypto/hashes), [dirs](https://github.com/dirs-dev/dirs-rs) | MIT; MIT or Apache-2.0 |
| [clap](https://github.com/clap-rs/clap), [ctrlc](https://github.com/Detegr/rust-ctrlc) | MIT or Apache-2.0 |
| [egui and eframe](https://github.com/emilk/egui) (the window) | MIT or Apache-2.0 |
| [rfd](https://github.com/PolyMeilex/rfd) (file dialogs), [fontique](https://github.com/linebender/parley) (system fonts) | MIT; Apache-2.0 or MIT |
| Fonts built into egui: Ubuntu Light, Hack, Noto Emoji, emoji-icon-font | Ubuntu Font Licence 1.0; MIT; SIL Open Font License 1.1; MIT |

[FFmpeg](https://ffmpeg.org) is not built in. If it is installed, MeloKopi calls it as a
separate program for the audio formats its own decoders do not read.

## Libraries used by the Python reference implementation

The Python implementation in `src/melokopi` is what the Rust programs were written after and
are tested against. It is not part of the released programs. Its dependencies are installed
by the package manager and are not redistributed in this repository.

| Package | License |
| --- | --- |
| [demucs](https://github.com/adefossez/demucs) | MIT (code) |
| [beat-this](https://github.com/CPJKU/beat_this) | MIT |
| [onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |
| [torch](https://github.com/pytorch/pytorch), [torchaudio](https://github.com/pytorch/audio) | BSD-3-Clause, BSD-2-Clause |
| [numpy](https://github.com/numpy/numpy) | BSD-3-Clause |
| [soundfile](https://github.com/bastibe/python-soundfile) | BSD-3-Clause; bundles libsndfile (LGPL-2.1-or-later) |
| [soxr](https://github.com/dofuuz/python-soxr) | LGPL-2.1-or-later |
| [ruamel.yaml](https://sourceforge.net/projects/ruamel-yaml/) | MIT |
| [mido](https://github.com/mido/mido) | MIT |
| NVIDIA CUDA runtime libraries (`nvidia-*`) | NVIDIA proprietary license; pulled in by PyTorch and ONNX Runtime on Linux |

It calls [FFmpeg](https://ffmpeg.org) as a separate program to read audio files.
