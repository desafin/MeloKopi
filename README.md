# MeloKopi

노래 파일에서 보컬 멜로디를 뽑아 [OpenUtau](https://github.com/stakira/OpenUtau) 프로젝트 파일(`.ustx`)로 만들어 주는 명령줄 도구예요. 결과물을 OpenUtau에서 열면 멜로디가 노트로 들어가 있고, 반주가 배경 트랙으로 깔려 있어요. 음원을 고르고 가사를 넣으면 바로 가상 가수가 그 멜로디를 부르게 할 수 있어요.

*MeloKopi turns the vocal melody of a song into an editable OpenUtau project (`.ustx`): notes, tempo, and the accompaniment on a backing track. Linux first, open source, command line.*

```
노래 파일 ──► 보컬 분리 ──► 노트 추출 ──► 박자 맞춤 ──► .ustx + 반주.wav
             (Demucs)      (GAME)       (Beat This!)
```

> **상태: 초기 버전(0.1)이에요.** Ubuntu + NVIDIA GPU에서만 시험했어요. 자동 추출 결과는 출발점이고, 음 길이나 끊김은 OpenUtau에서 손으로 다듬어야 해요.

## 꼭 알아둘 점

- **비상업 용도로만 쓰세요.** MeloKopi의 코드는 MIT 라이선스지만, 실행할 때 내려받는 모델 중 일부는 비상업 조건이에요. 자세한 내용은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있어요.
- **노래에는 저작권이 있어요.** 남의 곡에서 뽑은 멜로디(노트, MIDI, `.ustx`)도 그 곡의 저작물에 해당할 수 있어요. 개인 연습이나 취미로 쓰고, 공개하거나 수익을 내려면 원곡 권리자의 허락을 받으세요.
- **모델과 음원은 이 저장소에 들어 있지 않아요.** 모델은 처음 실행할 때 원래 배포처에서 자동으로 받고, 보이스뱅크는 직접 구해야 해요.

## 필요한 것

- Linux x86_64 (다른 환경은 시험하지 못했어요)
- [ffmpeg](https://ffmpeg.org) — `sudo apt install ffmpeg`
- [uv](https://docs.astral.sh/uv/) (Python 3.12 이상을 알아서 준비해 줘요)
- NVIDIA GPU 권장. 없어도 동작하지만 느려요
- 디스크: 실행 환경 약 6GB, 모델 약 0.4GB

## 설치

```bash
git clone https://github.com/desafin/MeloKopi.git
cd MeloKopi
uv sync
```

## 사용법

```bash
uv run melokopi 노래.mp3 -l ko
```

처음 실행하면 모델을 내려받느라 시간이 조금 걸려요. 끝나면 이런 폴더가 생겨요.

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
| `--device` | `auto`(기본값), `cuda`, `cpu` |

전체 목록은 `uv run melokopi --help`로 볼 수 있어요.

## OpenUtau에서 열기

1. [OpenUtau 릴리스 페이지](https://github.com/stakira/OpenUtau/releases)에서 Linux용 파일을 받아 실행해요.
2. 음원(보이스뱅크)을 하나 설치해요. 이용 약관은 음원마다 달라요.
3. `파일 → 열기`로 `.ustx` 파일을 열어요.
4. `Vocal` 트랙에서 가수를 골라요. 언어에 맞는 음소 변환기(phonemizer)도 함께 골라요.
5. 노트를 더블클릭해서 임시 가사를 실제 가사로 바꿔요.

트랙은 세 개가 들어 있어요. `Vocal`은 추출한 멜로디, `Instrumental`은 반주, `Original vocal (reference)`는 원래 보컬이에요. 원래 보컬은 음소거되어 있고, 비교해서 들을 때 켜면 돼요.

## 동작 방식

1. **읽기** — ffmpeg로 어떤 형식이든 읽어요.
2. **보컬 분리** — [Demucs](https://github.com/adefossez/demucs)로 보컬과 반주를 나눠요.
3. **노트 추출** — [GAME](https://github.com/openvpi/GAME)으로 보컬을 노트(시작, 길이, 음높이)로 바꿔요. OpenUtau에 내장된 변환 기능과 같은 모델이에요.
4. **박자 맞춤** — [Beat This!](https://github.com/CPJKU/beat_this)로 박과 마디 첫 박을 찾아 템포 격자를 만들어요. 마디 첫 박이 OpenUtau의 마디선에 오도록 곡 전체를 조금 뒤로 밀어요.
5. **쓰기** — 노트, 템포, 오디오 트랙을 `.ustx`로 저장해요.

노트와 오디오는 같은 시간 변환을 거치기 때문에, 템포 추정이 틀려도 둘은 어긋나지 않아요. 템포 추정이 틀리면 격자선의 위치만 달라져요.

## 얼마나 정확한가요

0.1 버전을 아래처럼 확인했어요. 시험곡은 정답 악보가 함께 공개된 [Children's Song Dataset](https://zenodo.org/records/4785016)의 동요 녹음이에요. 가수 한 명이 부른 깨끗한 녹음이라서, 편곡이 복잡한 실제 가요에서는 이보다 낮게 나올 거예요.

| 무엇을 | 어떻게 | 결과 |
| --- | --- | --- |
| 반주가 있는 곡의 템포와 마디 | 템포를 아는 보컬에 드럼·베이스를 합성해 붙인 6곡 | 6곡 모두 템포 일치, 박자표 일치(3/4 한 곡 포함), 마디선 오차 5틱(한 박의 1 %) 이내 |
| 반주가 있는 곡의 노트 | 같은 6곡을 보컬 분리부터 끝까지 실행해 정답 악보와 비교 | 일치도(F1) 0.80 (시작 시각 0.05초 이내 + 같은 음), 0.91 (0.1초 이내) |
| 한국어 노트 | 한국어 보컬 4곡 | 일치도 0.86 (0.05초), 0.94 (0.1초). 언어 설정을 바꿔도 차이가 없었어요 |
| 템포가 흔들리는 실제 연주 | 퍼블릭 도메인 녹음 1곡(노래 + 기타) | 노트의 95 %가 다른 음높이 추정기(pYIN)와 반음의 절반 이내로 일치 |
| `.ustx` 형식 | 다른 프로그램([LibreSVIP](https://github.com/SoulMelody/LibreSVIP))으로 읽기 | 템포, 박자표, 노트, 오디오 트랙을 모두 그대로 읽었어요 |

아직 확인하지 못한 것도 있어요. OpenUtau 화면에서 직접 열어 보는 것, 실제 가요 음원, 일본어 곡, Windows와 macOS예요.

## 한계

- **멜로디만 뽑아요.** 가사 인식은 아직 없어요.
- **한 번에 한 목소리만 따라가요.** 화음이나 코러스가 겹치는 곳은 결과가 불안정해요.
- **음이 끝나는 위치는 시작보다 덜 정확해요.** 끝 위치까지 맞은 노트는 절반에서 3분의 2 정도였어요. 노트 길이는 손으로 다듬는다고 생각하세요.
- **반주 없는 보컬만 넣으면 박자가 덜 정확해요.** 드럼이 없으면 박을 찾기 어려워요. 7곡 중 6곡은 템포를 맞혔지만, 박자표나 박의 위치가 반 박 어긋난 곡이 있었어요. 템포를 알면 `--bpm`으로 알려 주세요.
- **박자표는 틀릴 수 있어요.** 마디 첫 박이 뚜렷하지 않으면 4/4로 가정해요.
- **언어 지원은 모델을 따라요.** GAME은 영어·일본어·중국어·광둥어 설정이 있고, 한국어는 언어 구분 없는 모드로 처리해요.
- **노트 추출에는 무작위 요소가 있어요.** 같은 곡을 다시 돌리면 노트 몇 개가 달라질 수 있어요.

## 개발

```bash
uv sync
uv run pytest        # 단위 테스트 (모델 없이 실행돼요)
uv run ruff check src tests
```

## 라이선스

MeloKopi의 코드는 [MIT 라이선스](LICENSE)예요. 모델, 의존 라이브러리, 참고한 프로젝트의 조건은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리되어 있어요.
