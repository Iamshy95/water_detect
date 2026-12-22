# Floor Water Detection (RGB + HYBO iTFS-LITE-3)

바닥 위 투명 액체(물) 탐지를 위한 **RGB + HYBO iTFS-LITE-3** 다중 채널 데이터 수집 및 처리 레포지토리입니다.

- **센서**: HYBO iTFS-LITE-3 (940 nm iToF, `320×240`) + USB RGB 카메라 (`1280×960`)
- **거치대**: 좌우 배치 (높이 `10 cm`, 하향 `35°`)
- **정합 방식**: `RGB → Lite` 고정 바닥 평면 LUT (`calib/floor_lut.npz`), 정렬 해상도 `218 × 160`

---

## 1. 폴더 구조

```text
water_detect/
├── calib/
│   ├── calib_result.npz     # RGB 내부 + Lite↔RGB 외부 캘리브레이션
│   ├── calib_result.json    # 캘리브레이션 수치 요약
│   └── floor_lut.npz        # 10cm/35° 거치대 고정 바닥 평면 LUT
├── preprocess.py            # 바닥 평면 정합 및 카메라 유틸리티
├── collect_dataset.py       # 다중 채널 데이터 수집기 (ROS 2 + USB RGB)
├── win_cam_bridge.py        # WSL2 사용자용 Windows USB 카메라 브릿지
└── README.md
```

---

## 2. 최초 1회 설치 (Ubuntu 24.04 + ROS 2 Jazzy)

> **Ubuntu 22.04 + ROS 2 Humble** 환경에서도 동일하게 동작합니다. 아래 명령어에서 `/opt/ros/jazzy/setup.bash` 만 `/opt/ros/humble/setup.bash` 로 바꿔 실행하세요.

### 2-1. HYBO iTFS-LITE-3 ROS 2 드라이버 설치
```bash
mkdir -p ~/hybo_ws/src
cd ~/hybo_ws/src
git clone https://github.com/ilidar-tof/ilidar-ros2.git

cd ~/hybo_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select ilidar_lite_ros2 --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### 2-2. 필수 Python 패키지 설치
```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy
```

### 2-3. 레포지토리 클론
```bash
cd ~
git clone https://github.com/Iamshy95/water_detect.git
```

### 2-4. HYBO Lite USB-C 연결 확인
HYBO iTFS-LITE-3를 USB-C로 연결하면 리눅스에 USB 네트워크 인터페이스(`10.1.225.x`)가 자동 생성됩니다.
연결이 잡히지 않을 때만 아래 명령어로 확인하세요:

```bash
ip addr | grep -E "10\.1\.225|enx|usb"
```
자동 IP가 할당되지 않은 경우 (`enx...` 자리에 위에서 확인한 인터페이스명 입력):
```bash
sudo ip addr add 10.1.225.2/30 dev enx...
sudo ip link set enx... up
```

---

## 3. 데이터 수집 방법 (`collect_dataset.py`)

> 같은 3D 프린트 거치대와 센서 세트를 사용하는 경우, `calib/floor_lut.npz` 가 포함되어 있어 별도 캘리브레이션 없이 바로 수집할 수 있습니다.

### 터미널 1: HYBO Lite 드라이버 실행
```bash
source /opt/ros/jazzy/setup.bash
source ~/hybo_ws/install/setup.bash
ros2 launch ilidar_lite_ros2 lite.launch.py
```

### 터미널 2: 데이터 수집기 실행
`--user` 에 영문 이름, `--scene` 에 바닥 이름을 적어 실행합니다. (외장 USB RGB 카메라는 자동 탐지됩니다.)

```bash
source /opt/ros/jazzy/setup.bash
cd ~/water_detect
python3 collect_dataset.py --user name --scene floor
```

- `--scene` 예시: `tile1`, `carpet`, `wood`, `corridor` *(바닥 1종당 한 번만 실행해서 밝음/어두움 120장을 그대로 이어서 촬영하면 됩니다)*
- 외장 카메라 대신 내장 웹캠이 잡히는 경우 `--camera 4` 처럼 `/dev/videoN` 번호를 직접 지정하세요.

### WSL2 사용자용 USB 카메라 연결 (Windows 브릿지)
WSL2에서는 HYBO Lite는 인식되지만 USB RGB 카메라(`/dev/video*`)가 기본으로 잡히지 않습니다.
`usbipd` 나 커널 빌드 없이, **Windows에서 브릿지 스크립트만 켜둔 채** WSL2에서 수집기를 실행하면 자동 연결됩니다.

1. **Windows (PowerShell 또는 CMD)** 에서 최초 1회 OpenCV 설치 후 브릿지 실행:
   ```powershell
   pip install opencv-python
   python win_cam_bridge.py
   ```
   *(WSL2에 있는 파일을 Windows에서 바로 실행할 수도 있습니다: `python \\wsl$\Ubuntu\home\본인계정\water_detect\win_cam_bridge.py`)*
2. Windows 크롬에서 **`http://localhost:5000`** 을 열어 외장 USB 카메라 화면이 나오는지 확인합니다.
   - 내장 웹캠이 나오면 `python win_cam_bridge.py --camera 1` 처럼 번호를 바꿔 실행하세요. (`--list` 로 번호 확인 가능)
   - Windows 방화벽 팝업이 뜨면 **개인/공용 네트워크 모두 허용**을 눌러주세요.
3. 위 창을 켜둔 상태로 **WSL2**에서 평소처럼 `collect_dataset.py` 를 실행하면 자동으로 연결됩니다:
   ```bash
   source /opt/ros/jazzy/setup.bash
   cd ~/water_detect
   python3 collect_dataset.py --user name --scene floor
   ```
   *(방화벽 때문에 WSL2에서 연결이 안 되면, Windows PowerShell을 **관리자 권한**으로 열어 아래 1줄을 최초 1회 실행하세요)*:
   ```powershell
   New-NetFirewallRule -DisplayName "WSL2 Cam Bridge" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow
   ```

### 조작 키
| 키 | 기능 |
|---|---|
| **`1`** | 라벨을 **`NO_WATER` (물 없음)** 로 전환 |
| **`2`** | 라벨을 **`WATER` (물 있음)** 로 전환 |
| **`SPACE`** | 현재 프레임 1장 저장 |
| **`z`** | 방금 저장한 1장 취소 (Undo) |
| **`q` / `ESC`** | 종료 |

- 화면은 겹침 없는 **`2×2` 4분할** (**`RGB` / `Amp (흑백)` / `Amp 2D Gauss (흑백)` / `Depth`**) 로 표시되며, 저장 파일(`.npz`)에는 전처리 없는 **100% 원본 RAW 데이터**가 저장됩니다.

### 데이터 촬영 가이드 (바닥 1종당 120장 기준)
- **`--scene` 입력**: 바닥 종류 이름만 입력 (예: `tile1`, `carpet`, `wood` — 조명 유무는 따로 태그 안 나눠도 됩니다)
- **거치대는 항상 바닥에 평평하게 밀착**시켜 촬영하세요.

| 구분 | 목표 장수 | 구성 |
|---|---|---|
| **`NO_WATER` (`1`번)** | **60장** | 조명 있음 30장 + 조명 없음(어두움) 30장<br>(각각 **빈 바닥 10 + 일반 물체 10 + 물과 헷갈리는 것[비닐·반사·그림자 등] 10**) |
| **`WATER` (`2`번)** | **60장** | 조명(2) × 주변 물체 유무(2) × 물의 양(소·중·대, 3) × 거리/위치/모양 변화(5) = 60장 |

- **추천 촬영 순서 (바닥 청소 1번 컷)**:
  1. 물 붓기 전에 **`NO_WATER` 60장** (밝음 30 → 어두움 30) 먼저 촬영
  2. 물을 **`소 → 중 → 대`** 순서로 조금씩 더 부어가며 각 단계마다 20장씩 촬영 (`밝음 물체X 5 + 물체O 5` → `어두움 물체X 5 + 물체O 5`)
  3. *(물의 양 '소'는 걸레로 닦은 극박 물막 말고, 실제로 고여 있는 작은 물방울/소량 웅덩이 기준으로 촬영)*

### 저장 위치 및 데이터 업로드
촬영된 데이터는 기본적으로 **`~/water_detect/dataset/`** 폴더에 아래 구조로 자동 저장됩니다:

```text
~/water_detect/dataset/
├── no_water/*.npz     # 물 없음 (정렬 218×160 + 원본 Lite 320×240 RAW)
├── water/*.npz        # 물 있음 (정렬 218×160 + 원본 Lite 320×240 RAW)
├── raw_rgb/           # 원본 풀해상도 RGB (1280×960 JPG)
├── previews/          # 육안 검수용 2×2 썸네일 JPG
└── manifest.csv       # 촬영 메타데이터 (라벨·사용자·바닥·동기화 시간차)
```

촬영 완료 후 `~/water_detect/dataset/` 폴더 전체를 압축(`zip`)하여 아래 공유 드라이브에 업로드해 주세요. (파일명에 `날짜_시간_이름_바닥` 이 포함되어 있어 합쳐도 중복되지 않습니다.)

- **공유 Google Drive 링크**: *(추후 추가 예정)*

---

## 4. 트러블슈팅

- **HYBO 드라이버가 데이터를 받지 못할 때**: `iViewer` 가 켜져 있으면 UDP 포트 `7256` 이 충돌합니다. `iViewer` 를 종료한 뒤 드라이버를 실행하세요.
- **USB 카메라 번호 확인**: `ls /sys/class/video4linux/video*/name` 으로 확인 후 `--camera 4` 처럼 번호를 지정하세요.
