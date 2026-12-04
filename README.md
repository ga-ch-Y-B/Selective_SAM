<h1 align="center">Selective SAM</h1>

<p align="center">Frozen SAM 2.1 Tiny · RGB–depth fusion · Input-aware adapter selection</p>

DeLiVER 전방 RGB와 원시 depth를 사용해 box prompt 대상 분할을 수행합니다. SAM은 고정하고 depth adapter만 학습한 뒤, 선택기가 입력마다 융합 여부를 결정합니다.

![Clean depth test example: RGB, depth, ground truth, original SAM, fusion, and selective masks](assets/examples/adapter_on.png)

Clean depth 테스트 예시. 원본 SAM IoU 0.002 → 선택적 융합 0.982. 그림의 색상은 같은 RGB 프레임 위에 실제 예측 마스크를 표시한 것입니다.

## 결과

DeLiVER 공식 train 3,983장으로 학습하고 validation 2,005장으로 checkpoint와 선택 임계값을 정했습니다. 아래는 공식 test 1,897장의 대상별 평균 IoU입니다.

| Test depth | SAM 2.1 Tiny | 항상 융합 | 선택적 융합 |
|---|---:|---:|---:|
| 원본 | 0.7370 | 0.7907 | 0.7962 |
| 손상 | 0.7370 | 0.7663 | 0.7823 |

손상 행은 각 이미지에 배정한 잡음·픽셀 결측·영역 결측 중 하나를 depth에 적용한 결과입니다. 세 경로 모두 같은 RGB와 GT에서 만든 box prompt를 사용했습니다. 이 지표는 box prompt 이진 분할의 대상별 평균 IoU입니다.

![Damaged depth test example: selector bypasses fusion and keeps original SAM mask](assets/examples/adapter_off.png)

영역 결측 테스트 예시. 항상 융합하면 IoU가 0.977에서 0.378로 떨어지지만, 선택기는 adapter를 우회해 원본 마스크를 유지합니다. 선택기는 원본 SAM 마스크도 입력으로 사용하므로 정확도 우선 구성입니다.

## 준비

| 항목 | 다운로드 | 저장 위치 |
|---|---|---|
| SAM 2 소스 | [공식 저장소](https://github.com/facebookresearch/sam2) | `third_party/sam2/` |
| SAM 2.1 Tiny | [공식 checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) | `checkpoints/sam2.1_hiera_tiny.pt` |
| DeLiVER | [공식 저장소](https://github.com/InSAI-Lab/DELIVER) · [데이터 다운로드](https://huggingface.co/datasets/InSAI-Lab/DELIVER) | `data/DELIVER/` |
| Depth adapter | [adapter_best.pt](https://github.com/singolbang/Selective_SAM/releases/download/v1.0.1/adapter_best.pt) | `checkpoints/adapter_best.pt` |
| 선택기 | [gate_best.pt](https://github.com/singolbang/Selective_SAM/releases/download/v1.0.1/gate_best.pt) | `checkpoints/gate_best.pt` |

DeLiVER에서는 `img`, `depth`, `semantic`을 사용합니다. box는 별도 제공 주석이 아니라 [`targets_from_labels()`](selective_sam/data.py)에서 semantic label의 연결 영역으로 생성합니다. 목록 생성 코드는 [`manifest.py`](selective_sam/manifest.py)에 있습니다.

Python 3.10, PyTorch 2.5.1/CUDA 12.1에서 실행했습니다. SAM 2 소스는 커밋 `2b90b9f5ceec907a1c18123530e92e794ad901a4`를 사용했습니다.

```bash
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
git -C third_party/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-deps -e third_party/sam2
```

## 추론

두 추가 가중치와 `checkpoints/selection_policy.json`을 저장한 뒤 실행합니다. 직접 준비한 이미지에는 box 좌표를 입력합니다.

```bash
python -m selective_sam.infer \
  --rgb path/to/rgb.png --depth path/to/depth.png \
  --box 100 80 400 350 --mode selective --output results/prediction.png
```

`--mode`는 `baseline`, `fusion`, `selective`, `selective_zoom` 중 하나입니다. 배정된 손상 test 입력을 재현할 때는 manifest 생성 후 `--split test --index 0 --target-index 0 --damaged`를 사용합니다.

### 작은 대상 확대 추론

`--mode selective_zoom`은 대상 전체를 감싸는 박스를 입력받습니다. 먼저 기존 선택기로 전체 프레임을 분할합니다. 박스 너비와 높이가 각각 화면 너비와 높이의 25% 미만이면 박스 주변의 RGB·깊이·유효 픽셀 지도를 함께 잘라 최대 4배 확대해 같은 모델로 분할합니다. 전체 프레임 예측의 외접 사각형이 입력 박스와 이미 일치하면 확대 추론을 생략합니다.

두 예측의 외접 사각형을 각각 입력 박스와 비교해 사각형 IoU가 높은 예측을 채택합니다. 동점이면 전체 프레임 예측을 사용합니다. 최종 마스크는 원본 좌표로 돌려놓고 입력 박스 밖의 픽셀을 지웁니다. 박스가 실제 대상 일부를 잘라내면 해당 부분도 결과에서 빠지므로, 이런 입력에는 기존 `selective` 모드를 사용할 수 있습니다. 작은 대상은 RGB 인코딩이 최대 한 번 추가됩니다.

```bash
python -m selective_sam.infer --rgb path/to/rgb.png --depth path/to/depth.png --box 100 80 180 150 --mode selective_zoom
python -m selective_sam.evaluate_zoom --split val --limit 96
python -m selective_sam.evaluate_zoom --split test
```

비교 스크립트는 같은 대상과 깊이 손상 시드에 대해 기존 선택기, 기존 마스크의 박스 밖 픽셀만 제거한 결과, 확대 후보까지 비교한 결과의 IoU를 계산합니다. 대상별 기록은 `results/zoom_<split>_<이미지 수>.csv`에 저장됩니다. `--limit`을 지정하면 이미지 ID 해시 순으로 앞에서부터 선택합니다.

공식 validation에서 해시 순으로 뽑은 96장으로 방식을 정한 뒤, 공식 test 1,897장의 5,691개 대상에 적용했습니다. 아래 수치는 배포 가중치를 사용해 같은 실행에서 측정한 대상별 평균 IoU입니다.

| Test 깊이 | 기존 선택기 | 박스 밖만 제거 | 확대 후보 비교 + 박스 밖 제거 |
|---|---:|---:|---:|
| 원본 | 0.7962 | 0.7988 | **0.8063** |
| 손상 | 0.7823 | 0.7848 | **0.7877** |

확대 대상에 해당하는 작은 박스 1,837개에서 원본 깊이의 평균 IoU는 0.7417에서 0.7700으로, 손상 깊이에서는 0.7382에서 0.7523으로 올랐습니다. 전체 5,691개 중 기존보다 IoU가 낮아진 대상은 원본 깊이 310개, 손상 깊이 366개였습니다.

RTX 4070 Ti SUPER에서 테스트 이미지 32장의 원본 깊이와 박스 96개를 사용해 단일 박스 추론 시간을 측정했습니다. 워밍업 후 모델·파일 로딩을 제외한 평균은 기존 선택기 73.8 ms, 확대 후보 비교 91.6 ms였습니다. 측정 환경은 Python 3.12.10, PyTorch 2.12.0+cu126, FP32입니다.

![검증 예시. 화면 왼쪽의 장벽을 확대한 결과, 기존 마스크가 놓친 중앙 영역을 복원해 IoU가 0.570에서 0.867로 상승했습니다.](assets/examples/zoom_validation.png)

## 학습

설정은 `configs/final.yaml`과 `configs/gate_baseline.yaml`에 있습니다. SAM은 고정하며, adapter와 선택기를 같은 공식 train에서 순서대로 학습합니다.

```bash
python -m selective_sam.manifest
python -m selective_sam.train_adapter
python -m selective_sam.label_generation --split gate_train
python -m selective_sam.label_generation --split val
python -m selective_sam.train_gate_baseline
python -m selective_sam.label_generation --split test
python -m selective_sam.evaluate
```

Adapter를 다시 학습하면 해당 checkpoint로 선택기 라벨·가중치·정책도 다시 생성해야 합니다. 배포 가중치의 SHA256은 adapter `b7d437c3383dcd8e872895eb10d2847e4524a9da2ce3ff3001dd92bd22dbe82b`, 선택기 `e66a376b8570a198e540305e6efd1eef744e5b24c38718290e4a34cd9ee1df4a`입니다.
