# Real-IAD HVQ-Trans 224·320 해상도 비교군

이 브랜치는 `main`의 Dinomaly 실험에 대응하는 **HVQ-Trans 비교군**이다. 최초 79 epoch 체크포인트를 시작점으로 **84·89 epoch** 모델을 만든다. Dinomaly 50·55·60과 각각 **추가 0·5·10 epoch**로 대응시킨다.

| 공통 조건 | 설정 |
|---|---|
| 정상 학습 | 동일 Real-IAD 제품 1,200개, 30품목 |
| 학습 검증 | 동일 정상 290제품 |
| 임계값 보정 | 동일 원본 정상 450제품, 원본 불량 369제품 |
| 학습 단위 | **한 제품의 C1~C5 이미지 5장, optimizer 업데이트 1회** |
| 평가 | 원본 Test, 합성 미세불량 Final, 골든셋 V1~V4를 각각 실행 |

HVQ는 **224×224 또는 320×320** 입력을 쓰며, 인코더·코드북·Transformer를 동결하고 해당 품목의 **출력 projection만** 갱신한다. AdamW 학습률은 기존 Phase 2 projection 학습 기준인 `1e-5`다. 같은 모델에서 기존 해상도와 고해상도를 비교하고, Dinomaly와는 같은 데이터 및 추가 학습량에서 결과를 비교한다.

## 준비물과 설치

- Linux 또는 WSL, Python 3.12, Git, unzip, uv. 기본 GPU 환경은 CUDA 12.1용 PyTorch 2.5.1을 사용한다.
- 팀에서 전달받은 `HVQ224_team_assets.zip`과 `.zip.sha256`. ZIP에는 기존 HVQ 가중치·런타임, 동결된 학습·평가 명단과 기존 RT 점수가 있다.
- 팀 공유 Real-IAD 원본 및 통합 합성 데이터 디렉터리. 각 경로는 품목 폴더가 바로 보이는 위치다. 이 ZIP의 명단은 Dinomaly ZIP과 같은 파일 해시를 가진다.

```bash
git clone --branch hvq-comparison --single-branch \
  https://github.com/whrjsdnr/realiad-dinomaly-392-continuation.git realiad-hvq-comparison
cd realiad-hvq-comparison
uv sync --frozen --python 3.12

ASSET_ARCHIVE=/path/to/HVQ224_team_assets.zip
(cd "$(dirname "$ASSET_ARCHIVE")" && sha256sum -c "$(basename "$ASSET_ARCHIVE").sha256")
unzip "$ASSET_ARCHIVE" -d /path/to/hvq-experiment-data

ASSETS=/path/to/hvq-experiment-data/team-assets
REAL_ROOT=/path/to/Real-IAD/dataset
SYNTHETIC_ROOT=/path/to/Real-IAD-Synthetic
IMAGE_SIZE=320  # 기존 해상도 대조군은 224
RUN_DIR=/path/to/runs/hvq-$IMAGE_SIZE
DEVICE=cuda:0

hvq() {
  uv run --frozen python -m hvq224 \
    --assets "$ASSETS" --real-root "$REAL_ROOT" --synthetic-root "$SYNTHETIC_ROOT" \
    --out "$RUN_DIR" --image-size "$IMAGE_SIZE" --device "$DEVICE" --threads 2 "$@"
}
```

GPU가 없는 환경에서는 `DEVICE=cpu`를 지정한다. CPU용 PyTorch가 설치된 환경에서는 `python -m hvq224`를 직접 실행할 수도 있다.

## 해상도 비교

| 실험군 | 옵션 | 예시 결과 폴더 |
|---|---|---|
| 기존 크기 | `--image-size 224` | `runs/hvq-224` |
| 고해상도 | `--image-size 320` | `runs/hvq-320` |

위의 `IMAGE_SIZE`와 `RUN_DIR`을 함께 바꾸고, 각 해상도에서 사전 점검·학습·보정·Test 순서를 각각 수행한다. 두 실험군은 같은 초기 체크포인트와 데이터 ZIP, 제품 1개·5시점 배치, 추가 10 epoch를 사용한다. **기존 ZIP을 그대로 사용한다.**

특징 격자는 14×14에서 20×20으로 바뀐다. 79 epoch 체크포인트의 학습된 행·열 위치 임베딩만 14→20으로 선형 보간한다. 나머지 가중치는 그대로 불러오며, 추가 학습은 품목별 출력 projection에만 적용한다.

해상도별 출력 폴더, 추론 캐시, 체크포인트와 임계값은 별도로 관리한다. 한 폴더에서 다른 해상도로 학습을 이어가거나 보정값을 교차 적용하면 실행이 차단된다. 고해상도 모델의 GPU 최대 메모리는 팀 환경의 사전 점검에서 확인한다.

## 1. 검증 후 학습

```bash
hvq verify
hvq preflight --backward
hvq train
# 중단 뒤 같은 RUN_DIR과 옵션으로 재개
hvq train --resume
```

`verify`의 기본 동작은 파일 해시와 각 데이터 명단의 첫 제품을 확인하는 것이다. `verify --all-images`로 전체 이미지의 해시와 읽기 상태를 확인할 수 있다. `preflight --backward`에서 실제 정상 제품 1개로 유한한 손실·projection gradient와 `[5, 3, IMAGE_SIZE, IMAGE_SIZE]` 입력을 확인한다. 사전 점검의 optimizer 업데이트는 0회다.

정식 학습은 10 epoch 동안 정상 제품과 정상 검증만 읽는다. 제품마다 한 번 업데이트하고, 각 epoch의 `latest.pt`와 84·89 epoch를 저장한다. 모델 학습 로그는 `training.jsonl`, 완료 상태는 `training.json`에 기록한다. 학습·정상 검증은 공통 명단의 승인 크롭을 사용한다.

## 2. 임계값 고정 및 Test

```bash
hvq calibrate
hvq test --scope original_test
hvq test --scope synthetic_final
for version in V1 V2 V3 V4; do
  hvq test --scope "golden_${version}"
done
```

보정·Test는 **전체 프레임을 선택한 크기로 변환**한다. PyTorch FP32의 시점별 **heatmap_mean**을 계산하고, C1~C5 최대값을 제품 점수로 쓴다. 79·84·89 epoch 모두 원본 보정군에서 **미검률 15% 이내의 최소 과검률** 임계값을 따로 고정한다. 과거 ONNX FP16 임계값은 이번 비교에 재사용하지 않는다. 합성 미세불량에서 15%를 충족하는지는 별도 Test로 확인한다.

| 평가 | 제품 구성 |
|---|---|
| `original_test` | 원본 3,593제품 |
| `synthetic_final` | 합성 불량 6,641제품과 원본 정상 1,886제품 |
| `golden_V1`~`golden_V4` | 각 1,410제품. 원본·합성 불량을 분리해 표시 |
| `normal_reserve_diagnostic` | 정상 28제품, 과검 참고 |
| `calibration_synthetic_ng` | 합성 불량 8제품, 미검 참고 |

결과는 `tests/<scope>/results.json`과 epoch별 CSV에 저장한다. RT 점수가 있는 세트는 RT 단독과 **RT → HVQ** 직렬 결합도 집계한다. 비교 시 Dinomaly의 동일 scope와 추가 epoch를 맞춘다. 이미 평가 이력이 있는 세트 및 확인되지 않은 최초 모델의 학습 계보는 결과를 해석할 때 함께 고려한다.

```bash
uv run --frozen python -m unittest discover -s tests -v
```
