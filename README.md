# Milly로 주황 블록을 상자에 넣기

Milly 한 대와 USB 카메라 한 대 또는 두 대로 실행하는 π0.5 추론 예제입니다.
처음 사용한다면 [설치와 실행 가이드](GUIDE.md)를 따라 화면 연습부터 시작하세요.

아래 명령으로 저장소를 내려받으면 가이드와 같은 폴더 이름으로 시작할 수 있습니다.

```bash
git clone https://github.com/MotomindKR/milly-vla-runtime-release.git milly-vla-runtime
cd milly-vla-runtime
```

기존 데모의 시험 환경은 Ubuntu 24.04 LTS와 RTX 5080 Laptop GPU입니다.
[가이드](GUIDE.md)에서 CUDA 12.8과 기본 도구를 준비하고 체크포인트를 `projects/` 아래에 풀어 주세요.
처음에는 `--setup`으로 공개된 Milly SDK와 FlashRT를 `third_party/`에 받아 설치합니다.

```bash
./run_put_orange_block_into_box_inference.sh --setup
./run_put_orange_block_into_box_inference.sh --check
./run_put_orange_block_into_box_inference.sh --shadow-only
```

[추론 화면](http://127.0.0.1:8115)에서 **프로젝트 폴더 → 체크포인트** 순서로 모델을 선택하고 영상과 추론 결과를 확인합니다.
실제 동작을 시작하는 방법과 정지 방법은 [가이드](GUIDE.md)에 있습니다.

체크포인트와 데이터셋은 별도로 받습니다.
실시간 추론에 데이터셋은 필요하지 않습니다.
