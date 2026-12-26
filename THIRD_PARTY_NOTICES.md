# Third-party notices

MeloKopi's own code is released under the MIT License (see `LICENSE`). It builds on the work
listed here. Three things have separate terms and are worth reading before you use MeloKopi
for anything beyond a hobby:

1. **Model weights are not part of this repository.** They are downloaded at run time from
   their original publishers, and several are licensed for non-commercial use only.
2. **Songs are someone's copyrighted work.** A melody extracted from a song, as notes, MIDI or
   a `.ustx` project, is derived from that song.
3. **Voicebanks have their own terms of use**, set by whoever made each voice.

## Model weights downloaded at run time

| Model | Used for | Downloaded from | Terms |
| --- | --- | --- | --- |
| GAME 1.0.3 (ONNX, small/medium/large) | Turning the vocal into notes | <https://github.com/openvpi/GAME/releases/tag/v1.0.3> | **CC BY-NC-SA 4.0**. The release notes state: "The model files apply CC BY-NC-SA 4.0 license." Non-commercial use only. |
| Demucs `htdemucs` | Separating vocals from accompaniment | Hugging Face hub, `adefossez/HTDemucs`, fetched by the `demucs` package | **Unclear.** The Demucs README states: "The license of the weights is not clear: MusDB contains some data that were only usable for research purpose." Do not assume commercial use is allowed. |
| Beat This! `final0` | Finding beats and downbeats | <https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp>, fetched by the `beat_this` package | **MIT.** The project README adds: "some of the training files are fully copyrighted or under limited Creative Commons licenses, and it is up to the user to assess whether this may impact their use case." |

MeloKopi verifies the SHA-256 checksum of the GAME archive it downloads against the value
GitHub reports for the release asset.

## Code adapted into MeloKopi

### Audio Slicer (`src/melokopi/slicer.py`)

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

## Work MeloKopi follows without copying code

- **GAME** (MIT, Copyright (c) 2026 Team OpenVPI). `src/melokopi/game.py` implements the ONNX
  inference workflow described in GAME's `ONNX.md`.
- **OpenUtau** (MIT, Copyright (c) 2014 StAkira). The order of the GAME inference steps follows
  `OpenUtau.Core/Analysis/GameOnnxBackend.cs`, and the `.ustx` writer follows the format notes
  in the OpenUtau wiki and the classes in `OpenUtau.Core/Ustx`. OpenUtau itself is not bundled;
  install it from <https://github.com/stakira/OpenUtau>.

## Libraries installed as dependencies

These are installed by the package manager and are not redistributed in this repository.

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

[FFmpeg](https://ffmpeg.org) is called as a separate program to read audio files. It is not
bundled; install it from your distribution. It is licensed under the LGPL or GPL depending on
how it was built.
