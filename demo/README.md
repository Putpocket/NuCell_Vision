# NuCell Vision · Live Demo

세포핵 분할 결과를 웹에서 확인할 수 있게 만든 데모다. 사진을 넣으면 모델마다 전처리부터 분할, 원본 해상도 복원까지 진행한다.

## 주요 기능

- Classical, U-Net V2, Mask R-CNN V2, SAM 3 결과 비교
- 이미지 업로드 및 데이터셋 예제 선택
- 분할 마스크, 오버레이, 개별 핵 확인
- 핵 개수, 면적, 둘레, 원형도 등 형태계측
- 정답이 있는 예제의 Dice, IoU, Instance F1 비교
- PNG, CSV, NPZ 저장

## 실행 방법

기존 모델 환경과 체크포인트를 준비한 뒤 저장소 루트에서 실행하면 된다.

```bash
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
bash demo/run.sh
```

브라우저에서 `http://127.0.0.1:8000`으로 접속한다. 웹 서버는 FastAPI와 Uvicorn을 썼다.

U-Net과 Mask R-CNN은 기존 Python 환경에서, SAM 3는 전용 가상환경에서 실행한다. 모델 환경과 SAM 3 검증 결과 경로는 `NUCELL_BASE_PYTHON`, `NUCELL_SAM_PYTHON`, `NUCELL_SAM_CALIBRATION`으로 지정할 수 있다.

## 처리 방식

GPU 모델 세 개는 서버를 시작할 때 메모리에 올려 둔다. 고전 기법은 CPU에서 실행하고 GPU 모델은 순서대로 추론한다. 추론이 끝난 모델부터 형태계측 결과를 화면에 표시한다. 웹 서버는 worker 1개로 실행한다.

## 처리 시간 확인

웹 서버를 실행한 상태에서 다음 명령으로 BBBC038 이미지 100장의 처리 시간을 잴 수 있다.

```bash
python3 demo/benchmark.py --count 100
```
