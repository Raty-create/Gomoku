# 오목 배틀 (Gomoku)

C++ 오목 게임과 PyTorch 학습 모델을 결합한 프로젝트입니다.
C++ 프로그램이 게임을 진행하고, Python 추론 서버가 학습된 신경망으로 다음 수를 추천합니다.

- **C++ 클라이언트** (`main.cpp`, `Judgment.cpp`, `2023184011.h`): 19×19 규칙 오목 엔진, 흑 금수(삼삼·사사·육목) 판정, 자체 탐색 엔진(휴리스틱, VCF, 알파-베타), 소켓 통신
- **Python 추론 서버** (`inference_server.py`): 소켓으로 받은 판 상태로 다음 수를 계산해 돌려줌
- **학습·평가 스크립트**: 데이터 전처리, 모델 학습, 셀프플레이, 모델 비교

## 요구 사항

- Windows (WinSock, `conio.h` 사용)
- Visual Studio (C++20, 플랫폼 도구 집합 v145 이상) — `x64` 또는 `Win32` 구성
- Python 3.10 이상, `torch`, `numpy`
- NuGet 패키지 `Microsoft.ML.OnnxRuntime.Snpe 1.13.1` (`packages.config`에 정의)

## 1. C++ 프로그램 빌드 및 실행

### 빌드

1. Visual Studio에서 `오목 배틀.slnx` 솔루션을 엽니다.
2. NuGet 패키지 복원을 실행합니다. `packages/` 폴더에 `Microsoft.ML.OnnxRuntime.Snpe.1.13.1`이 있어야 합니다.
3. 구성(예: `Debug | x64`)을 선택하고 빌드합니다. 결과물은 `x64/Debug/오목 배틀.exe`에 생성됩니다.

명령줄에서 빌드하려면 Developer PowerShell에서:

```powershell
msbuild "오목 배틀.slnx" /p:Configuration=Debug /p:Platform=x64
```

### 실행

1. 먼저 Python 추론 서버를 실행합니다(아래 2번). 서버가 없어도 프로그램은 실행되지만 AI가 신경망 대신 자체 엔진만 사용합니다.
2. `x64/Debug/오목 배틀.exe`를 실행합니다.
3. 흑돌과 백돌이 번갈아 수를 두며 게임이 진행됩니다. 각 수마다 판이 표시되고, 아무 키나 누르면 다음 수로 넘어갑니다. `ESC`를 누르면 매 수 대기 없이 계속 진행됩니다.

### 신경망 연동 방식

- C++ 프로그램은 `127.0.0.1:65432`의 추론 서버에 연결합니다. 연결 타임아웃은 100ms입니다.
- 요청: 판 상태 361바이트(0=빈칸, 1=흑, 2=백) + 현재 차례 1바이트
- 응답: 추천 수 2바이트(리틀 엔디언, `x * 19 + y`)
- 응답이 없거나 추천 수가 흑 금수이면 C++ 자체 엔진으로 대신 둡니다.

## 2. Python 추론 서버 실행

```powershell
cd "오목 배틀"
pip install torch numpy
python inference_server.py
```

- 서버는 `127.0.0.1:65432`에서 대기합니다.
- 시작할 때 현재 폴더의 `omok_model_epoch_24.pth`를 불러옵니다. 파일이 없으면 먼저 학습을 실행해야 합니다(아래 4번).
- GPU가 있으면 자동으로 CUDA를 사용합니다.
- PyInstaller로 단일 실행 파일을 만들려면 `오목 배틀` 폴더에서 `pyinstaller inference_server.spec`을 실행합니다. 결과는 `dist/`에 생성됩니다.

## 3. 폴더 구성

```
오목 배틀/
  main.cpp, Judgment.cpp/.h     게임 진행 및 판정 로직
  2023184011.h                  AI 함수 구현 (탐색 엔진, 소켓 통신)
  inference_server.py           신경망 추론 소켓 서버
  inference_server.spec         PyInstaller 설정
  mcts.py                       MCTS (셀프플레이용)
  battle_models.py              모델 정의, 대국 비교
  preprocess_omok.py            Gomocup .psq 파일을 학습 데이터로 변환
  label_dataset.py              데이터 승패 라벨링
  generate_selfplay_data.py     셀프플레이 데이터 생성
  merge_datasets.py             데이터셋 병합
  train_omok.py, train_omok_v2.py   모델 학습
  evaluate_status.py, analyze_models.py, compare_models.py   모델 평가·비교
```

## 4. 학습 파이프라인 요약

모든 스크립트는 `오목 배틀` 폴더에서 실행합니다.

1. **데이터 준비**: `kibo_data/`에 Gomocup 형식의 `.psq` 기보를 넣고 `python preprocess_omok.py`로 `omok_dataset.npz`를 만듭니다.
2. **라벨링**: `python label_dataset.py`로 `omok_dataset_labeled.npz`를 만듭니다.
3. **학습**: `python train_omok.py`로 `omok_model_epoch_N.pth`를 만듭니다.
4. **셀프플레이(선택)**: `python generate_selfplay_data.py` → `python merge_datasets.py` → `python train_omok_v2.py`로 추가 학습합니다.
5. **평가**: `python evaluate_status.py`, `python analyze_models.py`, `python compare_models.py`, `python battle_models.py`

모델 구조(`OmokNet`: 시작 합성곱 + 잔차 블록 10개 + 정책 헤드/가치 헤드)는 모든 스크립트에서 동일해야 합니다. 입력은 `[내 돌, 상대 돌, 빈칸=1]` 3채널 19×19입니다.

## 5. 학습 모델과 데이터가 저장소에 없는 이유

학습 모델과 데이터는 크기가 크고, 스크립트로 다시 만들 수 있는 생성물이기 때문에 Git 저장소에서 제외했습니다(`.gitignore` 참고).

제외된 항목:

| 항목 | 예 | 다시 만드는 방법 |
| --- | --- | --- |
| 학습된 모델 | `omok_model_epoch_*.pth` | `train_omok.py` 실행 |
| 학습 데이터셋 | `omok_dataset*.npz`, `selfplay_data.npz` | `preprocess_omok.py` 등 실행 |
| 원본 기보 | `kibo_data/` (Gomocup `.psq`) | 외부에서 내려받아 `kibo_data/`에 배치 |
| 빌드 결과 | `x64/`, `build/`, `packages/`, `.vs/` | Visual Studio 빌드, NuGet 복원, PyInstaller |

`inference_server.py`는 `omok_model_epoch_24.pth`를 필요로 하므로, 저장소를 새로 받은 경우 먼저 데이터를 준비하고 학습을 실행해 모델 파일을 만들어야 추론 서버를 사용할 수 있습니다. 모델 없이도 C++ 프로그램은 자체 엔진으로 동작합니다.
