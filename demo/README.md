# NuCell Vision — Live Demo

기존 `extension` 브랜치의 모델/실험 설정을 변경하지 않는 실시간 분석용 웹 애플리케이션. 최신 발표자료 `NuCell_Vision_Presentation_ClearGraphs_Morphometry_Clean.html`의 CSS 색상 변수와 글꼴, 테두리, 그림자, 배지 스타일을 사용한다.

## 파일 배치

ZIP을 프로젝트 루트(`/root/nucell-extension`)에 풀면 `demo/`가 추가된다. 기존 체크포인트·데이터·가상환경은 포함하지 않으며, 수정하지 않는다. 기존 `demo/`가 있다면 덮어쓰기 전에 확인할 것.

## 실행 준비 (배포/프록시 설정 제외)

웹 전용 Python 환경에서 `fastapi`, `uvicorn`만 필요하다. 모델 환경은 기존 것을 사용한다. 인터넷 차단 VM이면 인터넷 접근 가능한 곳에서 호환 wheel을 준비하거나 이미 설치된 웹 환경을 지정한다. 기존 GPU 환경에 패키지를 추가할 필요 없다.

```sh
cd /root/nucell-extension
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
# 오프라인 환경: 위 pip 명령 대신 --no-index --find-links /path/to/wheels 사용
bash demo/run.sh
```

기본 바인딩 `127.0.0.1:8000`. 단일 Uvicorn worker 필수 (`--reload`, `--workers 2` 이상 금지). 여러 웹 프로세스가 모델을 각각 로딩하면 OOM이 날 수 있다. 이미 GPU를 점유하는 다른 프로그램 또는 데모 인스턴스는 종료 후 실행한다. 인증/HTTPS/외부 공개는 포함하지 않음. 신뢰하는 로컬 사용자/SSH 터널용이며 외부 공개 시 별도 접근제어 및 전송 암호화 필요.

환경변수로 경로 변경 가능:
- `NUCELL_WEB_PYTHON` (기본 `../.venv-demo/bin/python`, run.sh 기준)
- `NUCELL_BASE_PYTHON` (기본 `/root/nucell-vision/.venv/bin/python`)
- `NUCELL_SAM_PYTHON` (기본 프로젝트 `.venv-sam3/bin/python`)
- `NUCELL_SAM_CALIBRATION` (기본 `results/extensions/sam3_calibration_20261130_104223/selected.json`)
- `PORT` (기본 8000)

모델 경로: `checkpoints/{unet_v2.pth,maskrcnn_v2.pth,sam3.pt}`. 예제는 `splits/test.txt`, `data/monuseg_test/image_ids.txt`, `data/nuinsseg/image_ids.txt`를 사용한다. BBBC038 val 첫 장은 워밍업에만 사용한다.

## 구조

- FastAPI 웹 프로세스는 torch를 import하지 않는다.
- 기존 Python GPU worker: U-Net / Mask R-CNN 상주. SAM 전용 GPU worker: SAM3 상주. 두 GPU worker는 순차 실행하여 GPU 경합 방지. CPU worker는 Classical 및 형태계측/렌더링 수행. CPU 작업과 GPU 작업 병렬 실행.
- 기존 `evaluate_extension_baselines.build_predictor` 그대로 사용, SAM3 calibration의 provenance 검증 유지. 기존 Experiment 3 `feature`, `objects`, `match` 함수 그대로 추출. 연결 요소/개별 마스크도 기존 방식 유지. 모델 파일은 읽기 전용 사용.
- 공통 RGB 변환은 기존 평가와 동일한 Pillow `convert('RGB')` 방식. 고비트 TIFF의 정규화/다중 채널 합성은 별도로 구현하지 않음. 멀티페이지 TIFF는 거부. 원본 크기는 변경하지 않고, 모델별 입력 전처리 및 복원은 predictor에서 수행. 파일 20 MiB / 200만 픽셀 / 최대 변 2048px / 최소 변 16px 제한. 초과 시 명시적 오류. 이 제한은 데모 안전을 위한 임시 기본값이며 모든 크기에 대한 GPU 안정성을 보장하지 않는다.
- 작업 1개 실행 + 최대 3개 대기. 완료 작업 최근 10개 수준 보관. 결과는 서버 임시 디렉터리에 보관하며 정상 종료 시 제거. 영구 보존이 필요하면 다운로드. GPU OOM 시 해당 worker를 종료하고 새 요청을 차단; 로그 확인 후 서비스 재시작. 모델 자동 정밀도 변경 없음.
- 예제의 정답 마스크가 있으면 Dice, IoU, IoU >= 0.5 일대일 매칭 기반 Instance F1 표시. 업로드 이미지는 정답이 없어 평가 지표 미표시. 면적·길이는 픽셀 단위. 핵 0개일 때 평균 형태값은 null(—). 개별 핵 선택은 표시된 핵 중심의 최근접 선택 또는 번호 직접 선택. 겹친 인스턴스는 NPZ 및 CSV에 독립적으로 보존하지만 컬러 오버레이에서는 나중에 그린 마스크가 위에 보일 수 있다.
- `inference_ms`: RGB 배열 준비 이후 predictor 실행 및 동기화(모델별 전처리·복원 포함), `postprocess_ms`: 마스크 읽기/형태계측/이미지 출력/GT 비교, `elapsed_ms`: 서버 작업 시작부터 결과 완료까지, 브라우저 시간은 업로드·대기·polling 포함. 각 시간 범위가 다르다. 모델간 절대 속도 비교는 설정이 다름에 주의.

## 실제 서버 검증

1. GPU 상태 확인 (`nvidia-smi`), 서버 시작 후 3개 worker READY 확인.
2. BBBC038 예제 1장, MoNuSeg 및 NuInsSeg 1장씩 전체 모델 추론. 예제별 결과와 기존 평가 CSV의 개수/정량 지표 비교.
3. 실제 PNG/JPEG 업로드, 단일 모델, 핵 미검출, 입력 제한, CSV/PNG/NPZ 내려받기 확인.
4. 반복 테스트: `python3 demo/benchmark.py --count 100` (서버 실행 상태에서; 기본 BBBC038 test 전체 중 앞 100장). GPU 메모리는 서버의 `nvidia-smi`로 별도 관찰. 이 스크립트는 HTTP 작업 완료까지의 시간과 추론 시간 등을 기록한다. 100장 테스트는 아직 실제 GPU에서 실행하지 않았음.

모의 predictor를 사용한 API 통합 테스트, Python/JS 문법 검사를 완료했다. 실제 체크포인트/GPU/서버 네트워크와 100장 성능은 아직 검증하지 않았다.

개발용 통합 테스트: NumPy, OpenCV, Pillow, SciPy, FastAPI, httpx가 설치된 개발 환경에서 `python demo/tests/mock_integration.py`. 테스트는 임시 프로젝트와 모의 predictor를 사용하며 실제 모델 파일에 접근하지 않는다. 브라우저 자동 테스트는 실행 환경의 브라우저 접근 제한으로 완료하지 못했다.
