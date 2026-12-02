# NuCell Vision · Extension

기존 세포핵 분할 프로젝트에서 SAM 3 비교, 외부 데이터 평가, 핵 형태계측, 웹 데모를 추가한 브랜치다. 기존 고전 기법, U-Net V2, Mask R-CNN V2를 그대로 썼다.

## 데이터 준비

BBBC038은 기존 `splits/`의 이미지 ID를 그대로 쓴다. 외부 데이터는 MoNuSeg 테스트 이미지 14장과 NuInsSeg 조직병리 이미지 665장을 사용했다.

```text
data/stage1_train/
data/monuseg_test/
data/nuinsseg/
checkpoints/unet_v2.pth
checkpoints/maskrcnn_v2.pth
checkpoints/sam3.pt
```

MoNuSeg와 NuInsSeg는 `scripts/prepare_monuseg.py`, `scripts/prepare_nuinsseg.py`로 정리했다. 데이터와 가중치는 저장소에 올리지 않는다.

## 확장 실험

SAM 3는 추가 학습 없이 사용했다. BBBC038 검증 100장에서 프롬프트와 검출 임계값을 정했고, 최종 평가에는 `cell nuclei`와 0.3을 썼다.

```bash
python calibrate_sam3.py --checkpoint checkpoints/sam3.pt --output results/sam3_calibration
python evaluate_extension_baselines.py --model sam3 --dataset bbbc038 --checkpoint checkpoints/sam3.pt --sam3-settings results/sam3_calibration/selected.json --output results/sam3_test
```

MoNuSeg와 NuInsSeg에서도 모델을 다시 학습하지 않고 평가했다. Dice, IoU, 핵 개수 오차를 비교하고, 개별 핵은 IoU 0.5를 기준으로 정답과 짝지어 Instance F1과 면적, 둘레, 원형도 등의 오차를 구했다.

## 실행 환경

Debian 13과 RTX 4060 8GB를 썼다. U-Net과 Mask R-CNN은 PyTorch 2.6.0+cu124, SAM 3는 별도 환경에서 PyTorch 2.10.0+cu128과 BF16으로 실행했다.

## 웹 데모

사진을 직접 올리거나 예제 이미지를 골라 네 가지 방법의 분할 결과와 핵 개수, 형태계측 결과를 비교할 수 있다. GPU 모델은 메모리에 올려 둔 상태로 사용한다.

실행 방법은 [demo/README.md](demo/README.md)에 정리했다.
