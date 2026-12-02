# NuCell Vision · Live Demo

사진을 넣으면 Classical, U-Net V2, Mask R-CNN V2, SAM 3의 분할 결과와 핵 형태를 비교할 수 있다. GPU 모델은 메모리에 올려 두고 사용한다.

## 실행 방법

기존 모델 환경과 가중치를 준비한 뒤 저장소 루트에서 실행하면 된다.

```bash
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
bash demo/run.sh
```

브라우저에서 `http://127.0.0.1:8000`으로 접속한다.
