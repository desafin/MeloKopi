# MeloKopi

노래 파일에서 보컬 멜로디를 뽑아 [OpenUtau](https://github.com/openutau/OpenUtau) 프로젝트 파일(`.ustx`)로 만들어 주는 프로그램이에요. 결과물을 OpenUtau에서 열면 멜로디가 노트로 들어가 있고, 반주가 배경 트랙으로 깔려 있어요. 음원을 고르고 가사를 넣으면 바로 가상 가수가 그 멜로디를 부르게 할 수 있어요.

*MeloKopi turns the vocal melody of a song into an editable OpenUtau project (`.ustx`): notes, tempo, and the accompaniment on a backing track. A window to drop a song into and a command line tool, written in Rust, open source.*

```
노래 파일 ──► 보컬 분리 ──► 노트 추출 ──► 박자 맞춤 ──► .ustx + 반주.wav
             (Demucs)      (GAME)       (Beat This!)
```

> **상태: 0.2 버전이에요.** 0.1은 Python 명령줄 도구였고, 0.2부터는 Rust로 다시 써서 실행 파일로 배포해요. Python이나 PyTorch를 설치할 필요가 없어요. Linux(Ubuntu)에서만 시험했어요. 자동 추출 결과는 출발점이고, 음 길이나 끊김은 OpenUtau에서 손으로 다듬어야 해요.

## 꼭 알아둘 점

- **비상업 용도로만 쓰세요.** MeloKopi의 코드는 MIT 라이선스지만, 실행할 때 내려받는 모델 중 일부는 비상업 조건이에요. 자세한 내용은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있어요.
- **노래에는 저작권이 있어요.** 남의 곡에서 뽑은 멜로디(노트, MIDI, `.ustx`)도 그 곡의 저작물에 해당할 수 있어요. 개인 연습이나 취미로 쓰고, 공개하거나 수익을 내려면 원곡 권리자의 허락을 받으세요.
- **모델과 음원은 프로그램에 들어 있지 않아요.** 모델은 처음 변환할 때 자동으로 받고(약 0.4GB), 보이스뱅크는 직접 구해야 해요.

## 내려받기

[릴리스 페이지](https://github.com/desafin/MeloKopi/releases/latest)에서 운영체제에 맞는 압축 파일을 받아서 풀어요. 안에 프로그램이 두 개 들어 있어요.

| 파일 | 설명 |
| --- | --- |
| `melokopi-gui` | 창으로 쓰는 프로그램 |
| `melokopi` | 명령줄 프로그램 |

- **Linux x86_64**: glibc 2.39 이상이 필요해요 (Ubuntu 24.04 이상). 시험한 환경이에요.
- **Windows x86_64**: 자동으로 빌드만 해 두었고, 실제로 실행해 보지는 못했어요.
- **macOS**: 지원하지 않아요. macOS용 파일은 만들지 않아요.
- GPU는 쓰지 않아요. CPU만으로 3분짜리 곡을 1분쯤에 변환해요 (16코어 노트북 기준 약 50초).
- [ffmpeg](https://ffmpeg.org)는 없어도 돼요. mp3, m4a, flac, ogg, wav, aiff는 프로그램이 직접 읽어요. 그 밖의 형식(opus, 동영상 파일 등)이나 5.1채널 음원은 ffmpeg가 설치되어 있으면 읽어요.

## 창으로 쓰기

```bash
./melokopi-gui
```

1. 노래 파일을 창에 끌어다 놓거나 `파일 선택…`을 눌러요.
2. 노래 언어를 고르면 노트 나누기가 좋아지고, 임시 가사가 언어에 맞게 들어가요.
3. `변환 시작`을 눌러요. 처음에는 모델을 내려받느라 시간이 조금 걸려요.
4. 끝나면 `폴더 열기`로 결과를 확인해요.

결과는 노래 파일 옆의 `melokopi-out` 폴더에 생겨요. `변경…`으로 다른 곳을 고를 수 있고, 고른 곳은 창을 닫았다 열어도 기억해요. `노래 옆에 저장`을 누르면 처음대로 돌아가요. 템포, 퀀타이즈, 조옮김 같은 세부 설정은 `고급 설정`에 있고, 아래 명령줄 옵션과 같은 뜻이에요. 창의 언어는 오른쪽 위에서 한국어와 영어 중에 고를 수 있어요.

## 명령줄로 쓰기

```bash
./melokopi 노래.mp3 -l ko
```

끝나면 이런 폴더가 생겨요.

```
melokopi-out/노래/
├── 노래.ustx          OpenUtau 프로젝트
├── instrumental.wav   반주 (배경 트랙)
└── vocals.wav         분리된 원래 보컬 (음소거된 참고 트랙)
```

### 옵션

| 옵션 | 설명 |
| --- | --- |
| `-l`, `--language` | 노래 언어: `ja`, `en`, `ko`, `zh`, `yue`. 임시 가사를 언어에 맞게 고르고(일본어 `ら`, 한국어 `라`, 그 외 `la`), 모델이 지원하는 언어면 노트 나누기가 좋아져요 |
| `-o`, `--output-dir` | 결과 폴더를 만들 위치 (기본값 `melokopi-out`) |
| `--model` | 노트 추출 모델 크기: `small`, `medium`(기본값), `large` |
| `--bpm` | 템포를 직접 지정해요. 자동 추정이 절반이나 두 배로 잡혔을 때 쓰세요 |
| `--tempo-map` | `auto`(기본값): 템포가 일정하면 하나의 템포, 흔들리면 박자를 따라가는 템포 맵. `on`/`off`로 강제할 수 있어요 |
| `--quantize` | 노트를 격자에 맞춰요. `16`이면 16분음표 단위예요. 기본값은 가수의 타이밍을 그대로 유지해요 |
| `--transpose` | 모든 노트를 반음 단위로 옮겨요. 음원 음역에 맞출 때 `12`나 `-12`를 쓰세요 |
| `--lyric` | 모든 노트에 넣을 임시 가사 |
| `--no-separate` | 입력이 이미 보컬만 있는 파일일 때 분리 단계를 건너뛰어요 |
| `--keep-faint` | 다른 노트보다 훨씬 작은 소리의 노트도 남겨요. 기본값은 이런 노트를 보컬 트랙에 새어 들어온 반주로 보고 지워요 |
| `--midi` | 같은 멜로디를 MIDI 파일로도 저장해요 (다른 편집기용) |
| `--steps` | 노트 추출 모델의 반복 횟수 (기본값 8). 늘리면 느려지지만 더 정확해질 수 있어요 |
| `--device` | `auto`(기본값), `cpu`. 이 버전은 CPU로만 실행해요 |

전체 목록은 `./melokopi --help`로 볼 수 있어요.

### 모델을 두는 곳

모델은 처음 필요할 때 내려받아 `~/.cache/melokopi`에 두고 다음부터 다시 써요. 다른 곳에 두려면 환경 변수 `MELOKOPI_CACHE`로 폴더를 지정하세요. 내려받은 파일은 모두 SHA-256 체크섬을 확인한 다음에 써요.

| 모델 | 크기 | 받는 곳 |
| --- | --- | --- |
| GAME (노트 추출, `medium`) | 171MB | [openvpi/GAME](https://github.com/openvpi/GAME/releases/tag/v1.0.3) 릴리스 |
| Demucs `htdemucs` (보컬 분리) | 84MB | 원저자의 [Hugging Face 저장소](https://huggingface.co/adefossez/HTDemucs) |
| Beat This! `final0` (박자) | 81MB | 이 저장소의 `models-v1` 릴리스 (ONNX로 변환한 파일) |

Demucs의 가중치는 라이선스가 분명하지 않아서 MeloKopi가 다시 배포하지 않아요. 프로그램에는 가중치가 빠진 네트워크만 들어 있고, 원저자가 공개한 가중치 파일을 여러분의 컴퓨터에서 직접 받아 그 자리에서 합쳐요. Beat This!는 가중치까지 MIT 라이선스라서 ONNX로 변환한 파일을 이 저장소에서 배포해요.

## OpenUtau 설치

OpenUtau는 MeloKopi에 들어 있지 않아서 따로 받아야 해요. Linux용은 AppImage 파일 하나라서 설치 과정 없이 바로 실행할 수 있어요.

1. [OpenUtau 릴리스 페이지](https://github.com/openutau/OpenUtau/releases/latest)에서 `OpenUtau-linux-x64.AppImage`를 받아요.
2. 받은 폴더에서 실행 권한을 주고 실행해요.

   ```bash
   chmod +x OpenUtau-linux-x64.AppImage
   ./OpenUtau-linux-x64.AppImage
   ```

   FUSE 오류가 나면서 열리지 않으면 뒤에 `--appimage-extract-and-run`을 붙여서 실행해요.
3. 음원(보이스뱅크)을 하나 설치해요. 음원 압축 파일(`.zip`, `.rar`, `.uar`)을 OpenUtau 창에 끌어다 놓거나 `도구 → [가수] 설치`에서 골라요. 이용 약관은 음원마다 달라요.

메뉴 이름은 OpenUtau 0.1.576의 한국어 화면 기준이에요.

## OpenUtau에서 열기

1. OpenUtau에서 `파일 → 열기`로 `.ustx` 파일을 열어요.
2. `Vocal` 트랙에서 가수를 골라요. 언어에 맞는 음소 변환기(phonemizer)도 함께 골라요.
3. 노트를 더블클릭해서 임시 가사를 실제 가사로 바꿔요.

트랙은 세 개가 들어 있어요. `Vocal`은 추출한 멜로디, `Instrumental`은 반주, `Original vocal (reference)`는 원래 보컬이에요. 원래 보컬은 음소거되어 있고, 비교해서 들을 때 켜면 돼요.

## 동작 방식

1. **읽기** — 노래 파일을 44.1kHz 스테레오로 읽어요.
2. **보컬 분리** — [Demucs](https://github.com/adefossez/demucs)로 보컬과 반주를 나눠요.
3. **노트 추출** — [GAME](https://github.com/openvpi/GAME)으로 보컬을 노트(시작, 길이, 음높이)로 바꿔요. OpenUtau에 내장된 변환 기능과 같은 모델이에요.
4. **박자 맞춤** — [Beat This!](https://github.com/CPJKU/beat_this)로 박과 마디 첫 박을 찾아 템포 격자를 만들어요. 마디 첫 박이 OpenUtau의 마디선에 오도록 곡 전체를 조금 뒤로 밀어요.
5. **쓰기** — 노트, 템포, 오디오 트랙을 `.ustx`로 저장해요.

노트와 오디오는 같은 시간 변환을 거치기 때문에, 템포 추정이 틀려도 둘은 어긋나지 않아요. 템포 추정이 틀리면 격자선의 위치만 달라져요.

세 모델은 모두 [ONNX Runtime](https://onnxruntime.ai)으로 실행해요. 모델 앞뒤의 신호 처리(스펙트로그램, 구간 나누기, 박 고르기)는 Rust로 직접 구현했어요.

## 얼마나 정확한가요

### 0.2: Python 버전과 같은 결과가 나오는지

Rust 버전은 0.1의 Python 구현을 기준으로 단계마다 숫자를 맞춰 봤어요. 따로 적지 않은 줄의 시험곡은 3분짜리 노래 한 곡이에요.

| 무엇을 | 결과 |
| --- | --- |
| 보컬 분리 (같은 입력, Demucs의 무작위 이동 없이) | 보컬과 반주 모두 Python 결과와의 차이가 신호보다 93dB 이상 작아요 |
| 박과 마디 첫 박 | 원곡에서 박 433개와 마디 첫 박 112개가 모두 같은 위치. 보컬만 있는 파일에서도 박 197개가 모두 같아요 |
| 노트 추출 (같은 보컬 파일) | 노트 155개의 시작과 끝이 모두 같고, 음높이 차이는 0.00002 반음 이하 |
| 같은 보컬 파일을 끝까지 변환 | MIDI 파일이 바이트 단위로 같고, `.ustx`는 버전을 적은 줄만 달라요 |
| 다른 곡으로 한 번 더 (영어 동요, 보컬만, `-l en`) | 노트 235개, 박 242개, 템포 격자, 격자 위의 노트가 모두 같아요 |
| 템포 격자, 노트 배치, 파일 쓰기 | Python이 계산한 값 수천 건과 비트 단위로 같은지 `cargo test`가 확인해요 |
| 파일 읽기 | mp3, m4a, ogg, flac, wav, aiff를 ffmpeg가 읽은 결과와 비교: 길이와 시작 위치가 같아요 |

원곡을 넣어 끝까지 변환한 결과는 Python과 완전히 같지는 않아요. Python 버전은 보컬을 분리할 때 매번 무작위로 조금 이동시키기 때문에 실행할 때마다 결과가 달랐고(두 번 실행한 노트의 일치도 0.84), Rust 버전과 Python 버전의 일치도도 그와 같은 수준(0.85)이에요. Rust 버전은 무작위 요소를 없애서, 같은 파일을 여러 번 변환해도 음표와 템포가 똑같이 나왔어요. 분리된 보컬과 반주 wav는 실행할 때마다 극히 일부 샘플(약 0.06%)이 16비트 값으로 1만큼 다를 수 있어요. 계산 과정의 반올림 차이이고 귀로는 구별되지 않아요.

### 0.2: 정답 악보와 비교

정답 악보가 함께 공개된 [Children's Song Dataset](https://zenodo.org/records/4785016)의 반주 없는 동요 녹음 10곡(한국어 5곡, 영어 5곡)을 Rust 버전으로 변환해서 정답과 비교했어요. 시작 시각이 정답과 가깝고 음이 같으면 맞은 노트로 셌어요.

| 곡 | 일치도(F1), 시작 0.05초 이내 | 0.1초 이내 |
| --- | --- | --- |
| 한국어 5곡 (`kr001a`, `kr012b`, `kr023a`, `kr034b`, `kr045a`) | 0.90 | 0.95 |
| 영어 5곡 (`en001a`, `en012b`, `en023a`, `en034b`, `en045a`) | 0.69 | 0.84 |

영어 곡은 곡마다 차이가 컸어요. 세 곡은 0.1초 기준으로 0.95 이상이었지만 두 곡(`en012b`, `en023a`)은 0.66에 그쳤어요. 이 두 곡은 음을 끌어올리며 시작하는 부분을 짧은 노트로 따로 나눈 곳이 있고, 시작 시각이 정답과 0.05초 넘게 차이 나는 노트가 많았어요. 그중 `en012b`는 Python 버전으로도 돌려 봤는데 노트 235개, 박, 템포 격자가 Rust 버전과 완전히 같았어요. 그러니 이 차이는 모델의 한계이고 Rust로 옮기면서 생긴 것은 아니에요.

`python3 -I tools/export/evaluate_notes.py CSD.zip kr001a …`로 다시 재 볼 수 있어요.

### 0.1에서 확인한 것

아래는 0.1(Python) 버전으로 같은 데이터셋에서 확인한 내용이에요. 가수 한 명이 부른 깨끗한 녹음이라서, 편곡이 복잡한 실제 가요에서는 이보다 낮게 나올 거예요.

| 무엇을 | 어떻게 | 결과 |
| --- | --- | --- |
| 반주가 있는 곡의 템포와 마디 | 템포를 아는 보컬에 드럼·베이스를 합성해 붙인 6곡 | 6곡 모두 템포 일치, 박자표 일치(3/4 한 곡 포함), 마디선 오차 5틱(한 박의 1 %) 이내 |
| 반주가 있는 곡의 노트 | 같은 6곡을 보컬 분리부터 끝까지 실행해 정답 악보와 비교 | 일치도(F1) 0.80 (시작 시각 0.05초 이내 + 같은 음), 0.91 (0.1초 이내) |
| 한국어 노트 | 한국어 보컬 4곡 | 일치도 0.86 (0.05초), 0.94 (0.1초). 언어 설정을 바꿔도 차이가 없었어요 |
| 템포가 흔들리는 실제 연주 | 퍼블릭 도메인 녹음 1곡(노래 + 기타) | 노트의 95 %가 다른 음높이 추정기(pYIN)와 반음의 절반 이내로 일치 |
| `.ustx` 형식 | 다른 프로그램([LibreSVIP](https://github.com/SoulMelody/LibreSVIP))으로 읽기 | 템포, 박자표, 노트, 오디오 트랙을 모두 그대로 읽었어요 |

아직 확인하지 못한 것도 있어요. OpenUtau 화면에서 직접 열어 보는 것, 실제 가요 음원, 일본어 곡, Windows예요. 창 프로그램은 가상 화면에서 변환·취소·연속 변환까지 확인했고, 파일 선택 대화상자와 끌어다 놓기는 실제 데스크톱에서 아직 확인하지 못했어요.

## 한계

- **멜로디만 뽑아요.** 가사 인식은 아직 없어요.
- **한 번에 한 목소리만 따라가요.** 화음이나 코러스가 겹치는 곳은 결과가 불안정해요.
- **음이 끝나는 위치는 시작보다 덜 정확해요.** 끝 위치까지 맞은 노트는 절반에서 3분의 2 정도였어요. 노트 길이는 손으로 다듬는다고 생각하세요.
- **반주 없는 보컬만 넣으면 박자가 덜 정확해요.** 드럼이 없으면 박을 찾기 어려워요. 7곡 중 6곡은 템포를 맞혔지만, 박자표나 박의 위치가 반 박 어긋난 곡이 있었어요. 템포를 알면 `--bpm`으로 알려 주세요.
- **박자표는 틀릴 수 있어요.** 마디 첫 박이 뚜렷하지 않으면 4/4로 가정해요.
- **언어 지원은 모델을 따라요.** GAME은 영어·일본어·중국어·광둥어 설정이 있고, 한국어는 언어 구분 없는 모드로 처리해요.
- **GPU 가속은 아직 없어요.** 0.1에 있던 `--device cuda`는 이 버전에서 쓸 수 없어요.

## 소스에서 빌드하기

[Rust](https://rustup.rs) 1.95 이상이 필요해요.

```bash
git clone https://github.com/desafin/MeloKopi.git
cd MeloKopi
cargo build --release
```

`target/release/melokopi`와 `target/release/melokopi-gui`가 만들어져요. 빌드할 때 ONNX Runtime 라이브러리를 내려받아 실행 파일 안에 넣어요.

## 개발

지원하는 운영체제는 Linux와 Windows예요. macOS는 지원하지 않는 것이 방침이에요. 그래서 macOS용 빌드, macOS에서만 쓰이는 코드, macOS용 의존성은 넣지 않아요.

```
crates/melokopi-core   모델이 필요 없는 부분: 템포 격자, 구간 나누기, 노트 배치, .ustx와 MIDI 쓰기
crates/melokopi        오디오 읽기, 신호 처리, 모델 실행, 전체 변환 과정, 명령줄 프로그램
crates/melokopi-gui    창 프로그램
src/melokopi           0.1의 Python 구현. Rust 버전의 기준(reference)으로 남겨 두었어요
tools/export           모델을 ONNX로 변환하고, Rust와 Python의 결과를 비교하는 스크립트
tools/fixtures         Python 구현의 계산 결과를 Rust 테스트용 자료로 기록하는 스크립트
```

```bash
cargo test --workspace        # 모델이나 네트워크 없이 실행돼요
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
```

Python 쪽은 [uv](https://docs.astral.sh/uv/)로 준비해요. 모델을 다시 변환하거나 Rust와 비교할 때만 필요해요.

```bash
uv sync
uv run pytest                                        # Python 구현의 단위 테스트
uv run python tools/fixtures/make_fixtures.py        # Rust 테스트 자료 다시 만들기

# 모델을 ONNX로 다시 변환할 때
uv run --with onnx --with onnxscript python tools/export/export_beat_this.py   # build/onnx/beat_this-final0.onnx
uv run --with onnx --with onnxscript python tools/export/export_demucs.py      # build/onnx/htdemucs.onnx
uv run --with onnx python tools/export/pack_demucs.py build/onnx/htdemucs.onnx # 가중치를 뺀 네트워크를 crates/melokopi/assets에 기록
```

## 라이선스

MeloKopi의 코드는 [MIT 라이선스](LICENSE)예요. 모델, 의존 라이브러리, 참고한 프로젝트의 조건은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리되어 있어요.
