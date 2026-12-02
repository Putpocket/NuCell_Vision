# NuCell Vision · Extension

기존 세포핵 분할 프로젝트에 SAM 3, 외부 데이터 평가, 형태계측, 웹 데모를 추가했다.

## 확장 실험

- SAM 3는 추가 학습 없이 사용했다.
- BBBC038, MoNuSeg, NuInsSeg에서 네 가지 분할 방법을 비교했다.
- 분할 결과에서 핵 개수, 면적, 둘레, 원형도 등을 구했다.

## 웹 데모

사진을 넣으면 네 모델의 분할 결과와 형태계측 결과를 확인할 수 있다. 실행 방법은 [demo/README.md](demo/README.md)에 정리했다.
