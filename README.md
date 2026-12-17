# Real-IAD Dinomaly 392·448 해상도 비교 추가 학습

다섯 시점을 함께 처리하는 Dinomaly의 **50 → 55 → 60 epoch** 비교 실험이다. 고정된 Real-IAD 정상 1,200제품으로 추가 학습하고 55·60 epoch를 저장한다. 별도 정상 검증군 290제품은 재구성 손실 확인에 쓴다. 원본 정상 450제품과 원본 불량 369제품으로 체크포인트별 임계값을 확정한다.

## 준비물

- Linux 또는 WSL, Python 3.12, Git, unzip, uv. 팀 GPU에서 학습할 때는 CUDA 12.1용 PyTorch 2.5.1을 지원하는 드라이버가 필요하다. `--device cpu`도 지원하며 대규모 학습 전에 소량으로 속도와 메모리를 확인한다.
- 별도로 전달받은 `Dinomaly392_team_assets.zip`과 `.zip.sha256`. ZIP에는 epoch 50, DINOv2 백본, 고정 Dinomaly 소스, 평가·학습 명단과 데이터 감사 요약이 들어 있다.
- 공유 Real-IAD 원본 디렉터리와 통합 합성 데이터 디렉터리. 두 경로는 품목 폴더가 바로 보이는 지점이다. ZIP은 해당 이미지의 상대 경로와 SHA-256을 제공한다.
- 학습 체크포인트와 결과를 넣을 로컬 디스크. 중간 체크포인트 파일이 여러 개 생길 수 있어 **15 GiB 이상 여유**를 권장한다.

```bash
git clone https://github.com/whrjsdnr/realiad-dinomaly-392-continuation.git
cd realiad-dinomaly-392-continuation
uv sync --frozen --python 3.12

# ZIP과 체크섬 파일이 있는 디렉터리에서 먼저 sha256sum -c를 실행한다.
ASSET_ARCHIVE=/path/to/Dinomaly392_team_assets.zip
(cd "$(dirname "$ASSET_ARCHIVE")" && sha256sum -c "$(basename "$ASSET_ARCHIVE").sha256")
unzip "$ASSET_ARCHIVE" -d /path/to/experiment-data

ASSETS=/path/to/experiment-data/team-assets
REAL_ROOT=/path/to/Real-IAD/dataset
SYNTHETIC_ROOT=/path/to/Real-IAD-Synthetic
IMAGE_SIZE=448  # 기존 해상도 대조군은 392
RUN_DIR=/path/to/runs/dinomaly-$IMAGE_SIZE
DEVICE=cuda:0

dino() {
  uv run --frozen python -m dinomaly392 \
    --assets "$ASSETS" --real-root "$REAL_ROOT" --synthetic-root "$SYNTHETIC_ROOT" \
    --out "$RUN_DIR" --image-size "$IMAGE_SIZE" --device "$DEVICE" --threads 2 "$@"
}
```

## 해상도 비교

| 실험군 | 옵션 | 예시 결과 폴더 |
|---|---|---|
| 기존 크기 | `--image-size 392` | `runs/dinomaly-392` |
| 고해상도 | `--image-size 448` | `runs/dinomaly-448` |

위의 `IMAGE_SIZE`와 `RUN_DIR`을 함께 바꾸고, 각 해상도에서 사전 점검·학습·보정·Test 순서를 각각 수행한다. 두 실험군은 같은 초기 체크포인트와 데이터 ZIP, 제품 1개·5시점 배치, 추가 10 epoch를 사용한다. **기존 ZIP을 그대로 사용한다.**

DINOv2의 패치 격자는 28×28에서 32×32로 바뀐다. 위치 임베딩은 백본의 보간 경로를 사용하며, 히트맵 리사이즈와 상위 1% 평균도 선택한 해상도에 맞춘다.

해상도별 출력 폴더, 추론 캐시, 체크포인트와 임계값은 별도로 관리한다. 한 폴더에서 다른 해상도로 학습을 이어가거나 보정값을 교차 적용하면 실행이 차단된다. 고해상도 모델의 GPU 최대 메모리는 팀 환경의 사전 점검에서 확인한다.

## 1. 입력과 모델 확인

```bash
dino verify
dino preflight --backward
```

`verify`는 ZIP에서 가져온 가중치·매니페스트·소스 해시를 확인하고 각 데이터 역할의 첫 제품 C1~C5를 디코딩한다. 전수 이미지 확인은 `dino verify --all-images`로 실행한다. 실제 학습과 추론은 처리하는 이미지의 SHA-256을 다시 확인한다. `preflight --backward`는 정상 학습 제품만 로딩해 순전파·역전파와 배치 모양을 확인한다. 이 동작의 optimizer 업데이트는 0회다. 두 단계가 통과한 GPU에서 다음으로 넘어간다.

GPU가 없는 환경에서는 `--device cpu`를 사용한다. CPU에서 설치한 별도 PyTorch 환경의 경우 현재 환경의 `python -m dinomaly392`로 직접 실행해도 된다. CPU와 GPU 모두 제품 1개와 그 제품의 C1~C5 이미지 5장을 한 번에 입력한다.

## 2. 정상 데이터로 10 epoch 추가 학습

```bash
dino train
# 중단 후 같은 옵션과 RUN_DIR을 그대로 사용
dino train --resume
```

50 epoch 모델 가중치에서 새 optimizer를 시작하는 warm-start다. 기존 50 epoch 학습의 optimizer·스케줄러를 그대로 이어받는 실험과는 학습 조건이 다르다. 시작 학습률은 0.0002이고, 추가 10 epoch에 대해 cosine 스케줄을 사용한다. 초기 체크포인트의 step은 공식 Dinomaly hard-mining 진행 상태에 유지한다. 학습·정상 검증은 승인 크롭을 지정한 입력 크기로 변환한다. **제품 1개(C1~C5 이미지 5장)마다 optimizer를 한 번 업데이트**한다. 입력 모양은 `[1, 5, 3, IMAGE_SIZE, IMAGE_SIZE]`이며 gradient accumulation은 사용하지 않는다. 정상 1,200제품 기준으로 한 epoch는 1,200번, 추가 10 epoch는 12,000번 업데이트한다. 최초 50 epoch 모델의 기존 학습은 제품 4개 배치였다.

매 epoch 완료 시 `latest.pt`를 저장하고, 55·60 epoch는 별도 파일로 보존한다. 중단되면 마지막으로 완료된 epoch 경계에서 이어서 실행한다. 로그는 `training.jsonl`, 완료 상태는 `training.json`에서 확인한다. 학습 명령의 입출력은 정상 학습과 정상 검증으로 제한된다.

## 3. 임계값 동결

```bash
dino calibrate
```

50·55·60을 같은 원본 보정군에서 평가한다. 각 모델에서 **미검률 15% 이하일 때 과검률이 가장 낮은 제품 임계값**을 `thresholds.json`에 저장한다. 이 작업은 보정군 점수만 읽는다. Test는 동결된 임계값과 체크포인트 SHA-256을 다시 대조한다. 보정과 Test는 기존 Phase 2와 같은 **전체 프레임을 선택한 크기로 변환**한다.

합성 개발 진단 8제품은 표본이 작아 임계값 적합에 쓰지 않는다. 따라서 미세불량 미검률 15% 달성 여부는 아래 별도 Test에서 실제로 확인한다.

## 4. Test를 각각 실행

```bash
dino test --scope original_test
dino test --scope synthetic_final
for version in V1 V2 V3 V4; do
  dino test --scope "golden_${version}"
done
```

| 평가 | 구성 |
|---|---|
| `original_test` | 원본 3,593제품 |
| `synthetic_final` | 합성 불량 6,641제품과 원본 정상 1,886제품 |
| `golden_V1` ~ `golden_V4` | 각 1,410제품. 원본·합성 불량 결과를 따로 집계 |
| `normal_reserve_diagnostic` | 별도 정상 28제품, 과검 진단 |
| `calibration_synthetic_ng` | 합성 개발 불량 8제품, 참고용 미검 진단 |

`tests/<scope>/results.json`에는 50·55·60의 FP·FN·과검률·미검률·F1·AUROC·AUPRC를 저장한다. 기준 RT 점수가 있는 세트에서는 RT 단독·Dinomaly 단독·RT→Dinomaly 직렬 결합을 포함한다. 각 epoch의 CSV에는 제품 점수와 C1~C5 시점별 점수가 들어 있다. 대상 이미지·체크포인트가 같은 점수는 SQLite에 기록해 골든셋 간 중복 추론을 줄인다. 평가 결과의 서로 다른 세트를 하나로 합산하면 반복 제품이 중복 계산될 수 있다.

최종 비교는 먼저 기존 원본 성능과 미세불량 미검률을 확인하고, 그 조건에서 정상 과검이 줄었는지 본다. 역사적 epoch 50 학습 명단이 완전히 복구되지 않았으므로, 이전 학습 노출 여부와 실험 간 반복 표본은 데이터 감사 요약과 함께 확인한다.

## 구현 검증

```bash
uv run --frozen python -m unittest discover -s tests -v
```

팀 배포 전 검증 범위는 로컬 CPU 입력·체크포인트·순전파·역전파 점검과 단위 검증이다. 팀 GPU의 제품 1개·5시점 배치 메모리와 처리 시간은 팀 환경에서 측정한다.
