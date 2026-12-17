# 5-Channel Floor Water Detection (RGB + HYBO iTFS-LITE-3)

로봇청소기/UGV 전방 바닥의 **투명 액체(물)** 를 탐지하기 위한 **5채널 MobileNetV2 (`RGB + Depth + Amplitude`)** 데이터 수집·학습·실시간 추론 파이프라인입니다.

- **센서**: HYBO iTFS-LITE-3 (940 nm iToF, `320×240`) + USB RGB 카메라 (`1280×960`)
- **거치대**: 좌우 배치 (높이 `10 cm`, 하향 `35°`, 실측 베이스라인 `28.4 mm`)
- **정합 방식**: `RGB → Lite` 고정 바닥 평면 LUT (`calib/floor_lut.npz`)
  - Lite Depth·Amplitude **100% 원본 무손실**
  - 정렬 해상도 **`218 × 160`** (전방 바닥 `5 ~ 88 cm`, 폭 `37 ~ 75 cm`)
  - 울렁거림 0%, 정합 시간 `< 0.5 ms`, 추론 시간 `~6.4 ms` (CPU)

---

## 1. 폴더 구조

```text
water_detect_5ch/
├── calib/
│   ├── calib_result.npz     # RGB 내부 + Lite↔RGB 외부 캘리브레이션
│   ├── calib_result.json    # 캘리브레이션 수치 요약
│   └── floor_lut.npz        # 10cm/35° 거치대 고정 바닥 평면 LUT
├── preprocess.py            # 정합(FloorLutAligner) + 3ch/5ch/6ch 공통 전처리
├── collect_dataset.py       # 팀원 공용 데이터 수집기 (ROS 2 + USB RGB)
├── train_5ch.py             # ImageNet 전이학습 MobileNetV2 학습 + ONNX 변환
├── live_infer.py            # 실시간 물/비물 판별 데모 (PyTorch 불필요)
└── README.md
```

> **주의**: `dataset/`, `runs/`, `*.onnx`, `*.pt` 는 `.gitignore` 로 제외되어 있습니다. **데이터와 모델 파일은 GitHub에 올리지 말고 Google Drive로 공유하세요.**

---

## 2. 최초 1회 설치 (팀원 PC — Ubuntu + ROS 2 Jazzy)

### 2-1. HYBO iTFS-LITE-3 ROS 2 드라이버 설치
팀원 PC에 ROS 2 Jazzy가 설치되어 있고 HYBO 드라이버만 없는 경우, 아래 그대로 복사해서 실행합니다.

```bash
mkdir -p ~/hybo_ws/src
cd ~/hybo_ws/src
git clone https://github.com/ilidar-tof/ilidar-ros2.git

cd ~/hybo_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select ilidar_lite_ros2 --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### 2-2. 기본 Python 패키지 확인 (데이터 수집·실시간 추론용)
데이터 수집과 실시간 추론(`live_infer.py`)은 **PyTorch 없이** Ubuntu 기본 패키지만으로 돌아갑니다.

```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy
```

### 2-3. 이 레포지토리 클론
```bash
cd ~
git clone https://github.com/Iamshy95/water_detect.git water_detect_5ch
```

### 2-4. HYBO Lite USB-C 연결 확인
HYBO iTFS-LITE-3를 USB-C로 꽂으면 리눅스에 USB 네트워크 인터페이스(`10.1.225.x`)가 자동 생성됩니다.
만약 드라이버 실행 시 센서 연결이 안 되면 아래로 인터페이스를 확인하세요:

```bash
ip addr | grep -E "10\.1\.225|enx|usb"
```
자동 IP가 안 잡힌 경우(인터페이스 이름이 `enx...` 등일 때):
```bash
sudo ip addr add 10.1.225.2/30 dev <인터페이스명>
sudo ip link set <인터페이스명> up
```

---

## 3. 데이터 수집 방법 (`collect_dataset.py`)

> **같은 3D 프린트 거치대 + 같은 RGB/Lite 세트**를 쓰면 `calib/floor_lut.npz` 를 그대로 재사용하므로 별도 캘리브레이션이 필요 없습니다.

### 터미널 1: HYBO Lite 드라이버 실행
```bash
source /opt/ros/jazzy/setup.bash
source ~/hybo_ws/install/setup.bash   # 본인 PC는 ~/ws/itfs110_ros2_ws/install/setup.bash
ros2 launch ilidar_lite_ros2 lite.launch.py
```

### 터미널 2: 데이터 수집기 실행
`--user` 에 본인 이름(영문), `--scene` 에 바닥/조명 조건을 적고 실행합니다. (USB RGB 카메라는 자동 탐지됩니다.)

```bash
source /opt/ros/jazzy/setup.bash
cd ~/water_detect_5ch
python3 collect_dataset.py --user kim --scene tile_bright
```

- `--scene` 예시: `tile_bright`, `tile_dim`, `wood_window`, `linoleum_shadow`, `corridor_bright`
- 자동 탐지가 노트북 내장 캠을 잡을 경우: `--camera 4` 처럼 `/dev/videoN` 번호를 직접 지정하세요.

### 수집기 조작 키
| 키 | 기능 |
|---|---|
| **`1`** | 라벨을 **`NO_WATER` (마른 바닥)** 로 전환 (상단 청록색 바, 자동저장 일시정지) |
| **`2`** | 라벨을 **`WATER` (물 있음)** 로 전환 (상단 빨간색 바, 자동저장 일시정지) |
| **`SPACE`** | 현재 프레임 1장 즉시 저장 |
| **`a`** | **자동 연속 저장 ON/OFF** (기본 `0.6초` 간격 — 천천히 옮기며 찍을 때 편리) |
| **`z`** | **방금 찍은 1장 즉시 취소 (Undo)** |
| **`c`** | 화면 Amplitude 밝기 스케일 전환 (`p1_99` / `log`) |
| **`q` / `ESC`** | 종료 |

### 좋은 데이터 촬영 가이드 (중요!)
1. **거치대는 반드시 바닥에 평평하게 밀착**해서 찍기 (공중에 들고 찍으면 바닥 LUT 정합이 어긋남).
2. **`no_water` (마른 바닥)를 최소 1:1 (또는 약간 더 많게)** 확보하기:
   - 물 붓기 전 **똑같은 바닥 자리**에서도 반드시 마른 상태로 촬영 (배경 커닝 방지).
   - **Hard Negative 필수 포함**: 조명 반사(글레어), 그림자, 전선/케이블, 의자 다리, 펜, 종이, 투명 비닐 등 *"물 아닌 물체/반사"* 가 있는 바닥도 `no_water` 로 넉넉히 촬영.
3. **물 웅덩이 1개당 10~20장**이 적당:
   - 한 자리에서 정지 연사하지 말고, 거치대를 앞뒤(`15~65 cm`)·좌우·각도 바꿔가며 10~20장 촬영 → 이후 물 모양을 바꾸거나 다른 바닥으로 이동.
   - 물이 화면 맨 끝 모서리에 손톱만큼만 걸쳐 잘리지 않도록 화면 안에 들어오게 촬영.
4. **다양한 바닥·조명 확보**: 타일, 장판, 마루, 복도, 어두운 바닥 / 형광등, 어두운 실내, 창가 자연광.

### 데이터 취합 (Google Drive 업로드)
촬영이 끝나면 `dataset/` 폴더 안에 아래 파일들이 자동 생성됩니다:
- `dataset/no_water/*.npz`, `dataset/water/*.npz` (정렬된 `218×160` 5ch + 원본 Lite `320×240` Depth·Amp·Int)
- `dataset/raw_rgb/` (원본 풀해상도 `1280×960` RGB JPG — 기본 자동 저장)
- `dataset/previews/` (육안 검수용 3분할 JPG — 흔들린 사진이 있으면 여기서 확인 후 같은 이름 `.npz` 삭제)
- `dataset/manifest.csv`

파일명에 `날짜_시간_이름_장면` 이 들어가서 **팀원들끼리 폴더를 그대로 합쳐도 파일명이 절대 겹치지 않습니다.**
`dataset/` 폴더를 압축(`zip`)해서 공유 Google Drive에 올려주세요.

---

## 4. 모델 학습 (`train_5ch.py`)

학습은 PyTorch가 설치된 가상환경에서 실행합니다. (데이터 수집만 하는 팀원은 실행할 필요 없습니다.)

### (최초 1회) 학습용 venv 생성
```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision onnx onnxruntime numpy
```
*(본인 PC는 기존 `/home/shy/ws/liquid_ws/mobilenet_benchmark/.venv/bin/python` 그대로 사용 가능)*

### 학습 실행 & 전처리/채널 비교 실험 (Ablation)
데이터는 가공 없는 **100% raw** 로 저장되므로, 재촬영 없이 아래 옵션만 바꿔 모든 비교 실험을 돌릴 수 있습니다:

```bash
PY=/home/shy/ws/liquid_ws/mobilenet_benchmark/.venv/bin/python

# 기본 5채널 (RGB + raw Depth + raw Amp)
$PY train_5ch.py --channels 5 --amp-mode raw --depth-mode raw --epochs 20

# 채널 수 비교: RGB 단독(3ch) / Depth 제외(4ch) / Intensity 포함(6ch)
$PY train_5ch.py --channels 3 --epochs 20
$PY train_5ch.py --channels 4 --amp-mode gauss --epochs 20
$PY train_5ch.py --channels 6 --amp-mode gauss --depth-mode residual --epochs 20

# Amp 전처리 비교: raw | log | dist3 (A*d^3) | gauss (Gaussian 배경 보정)
# Depth 전처리 비교: raw | residual (고정 바닥 평면 대비 잔차 depth - floor_x_m)
$PY train_5ch.py --channels 5 --amp-mode gauss --depth-mode residual --epochs 20
```

학습이 끝나면 `runs/exp_*/` 폴더에 아래 파일이 저장됩니다:
- `best_<C>ch.onnx` — 실시간 추론용 ONNX 모델 (OpenCV `cv2.dnn` 및 `onnxruntime` 호환)
- `best_<C>ch.pt` — PyTorch 체크포인트
- `train_summary.json` — 채널·전처리 모드(`live_infer.py` 자동 인식), 검증 정확도, F1, 혼동행렬 요약

---

## 5. 실시간 물 판별 데모 (`live_infer.py`)

터미널 1에서 HYBO 드라이버가 켜진 상태에서, **시스템 `python3`** 으로 바로 실행합니다 (PyTorch 불필요):

```bash
source /opt/ros/jazzy/setup.bash
cd ~/water_detect_5ch
python3 live_infer.py --model runs/exp_5ch/best_5ch.onnx
```

- 상단 바에 실시간 **`WATER DETECTED`** / **`NO WATER (DRY)`** 와 확률 게이지, 추론 시간(`ms`)이 표시됩니다.
- 단축키: `s`(확률 스무딩 ON/OFF), `c`(Amp 스케일), `SPACE`(스크린샷 저장), `q`(종료)

---

## 6. 트러블슈팅

- **HYBO 드라이버가 데이터를 못 받을 때**: `iViewer` 앱이 켜져 있으면 UDP 포트 `7256` 이 충돌합니다. `iViewer` 를 완전히 닫고 드라이버를 실행하세요.
- **USB 카메라 대신 노트북 내장 캠이 뜰 때**: `ls /sys/class/video4linux/video*/name` 로 번호 확인 후 `--camera <N>` 옵션으로 지정하세요.
- **거치대 높이/각도를 바꿨을 때**: 기존 `calib_live_overlay.py` 로 빈 바닥에서 `g` 키를 눌러 `floor_lut.npz` 만 새로 저장한 뒤 `calib/floor_lut.npz` 에 덮어쓰면 됩니다.
