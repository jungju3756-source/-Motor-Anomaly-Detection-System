# Motor Anomaly Detection System

모터 진동 센서(3축 가속도계)를 이용한 이상 탐지 시스템.  
RP2040 Connect 내장 IMU로 데이터를 수집하고, Isolation Forest 모델로 정상/고장을 실시간 판별한다.

---

## 하드웨어

| 부품 | 역할 |
|------|------|
| Arduino Nano RP2040 Connect | 3축 가속도 데이터 수집 + WiFi 전송 |
| 모터 테스트 벤치 | 정상/고장 상태 재현 (회전축 편심으로 고장 유발) |

> RP2040은 모터 회전축 옆에 부착. 회전축을 옆으로 밀면 진동이 커지며 고장 상태가 됨.

---

## 시스템 구조

```
RP2040 (IMU 200Hz 수집)
  └─ WiFi HTTP POST ──▶ server.py
                            └─ feature_extraction.py (33개 특징)
                                  └─ Isolation Forest 모델
                                        └─ NORMAL / FAULT 판정 → 터미널 출력
```

---

## 설치

```bash
# 가상환경 생성
uv venv .venv

# 의존성 설치
uv add scikit-learn scipy seaborn pandas numpy matplotlib flask pillow
```

---

## 파일 설명

| 파일 | 설명 |
|------|------|
| `motor_sensor.ino` | RP2040 펌웨어. 200Hz로 IMU 수집 → WiFi HTTP POST. USB 없이 독립 동작 |
| `feature_extraction.py` | CSV 1개 → 33개 특징 추출 (시간 도메인 × 3축 + 주파수 도메인 × 3축) |
| `anomaly_detection.py` | 이상 탐지 학습 파이프라인. 정상 데이터 80%로 Isolation Forest 학습 → model.pkl 저장 |
| `server.py` | 실시간 탐지 서버 (TCP 소켓, port 5000). RP2040 데이터 수신 → 판정 → 터미널 출력 |
| `collect_normal.py` | 정상 데이터 수집 서버. training-data-new/normal/ 에 CSV 저장 |
| `collect_fault.py` | 고장 데이터 수집 서버. 상단 FAULT_CLASS 변수로 유형 지정 |
| `simulation.py` | GUI 시뮬레이션. 학습 데이터로 정상/고장 재현, 사진 + 파형 + 로그 표시 |
| `predict.py` | CSV 파일 1개를 입력받아 즉시 판정 |

---

## 사용 방법

### 1. 데이터 수집

```bash
# 정상 데이터 수집 (모터 정상 작동 상태)
uv run python collect_normal.py

# 고장 데이터 수집 (collect_fault.py 상단 FAULT_CLASS 변경 후 실행)
uv run python collect_fault.py
```

### 2. 모델 학습

```bash
uv run python anomaly_detection.py
```

- `training-data/` 기준으로 학습 (다른 디렉토리 사용 시 `BASE_DIR` 변경)
- `model.pkl`, `scaler.pkl` 저장됨

### 3. 실시간 탐지

```bash
uv run python server.py
```

RP2040 전원 인가 → 자동으로 WiFi 연결 후 3초마다 데이터 전송

```
=============================================
  Motor Anomaly Detection  |  Live Monitor
=============================================
[21:45:01]  [OK]   NORMAL  (score: +0.0584)
[21:45:07]  [!!]   FAULT   (score: -0.2430)  <-- ANOMALY
```

### 4. 시뮬레이션 (GUI)

```bash
uv run python simulation.py
```

- **▶ START**: 시뮬레이션 시작
- **NORMAL → FAULT** 버튼: 눌러서 정상 ↔ 고장 상태 전환

### 5. 단일 파일 판정

```bash
uv run python predict.py training-data/normal/0000.csv
```

---

## 데이터 구조

```
training-data/
├── normal/    # 정상 (286개)
├── fault1/    # 고장 유형 1 (589개)
├── fault2/    # 고장 유형 2 (585개)
└── fault3/    # 고장 유형 3 (585개)
```

- CSV: 헤더 없음, 3열 (X, Y, Z 가속도, 단위 g), 파일당 200샘플 고정
- 샘플링: 200Hz (1파일 = 1초)

---

## 모델 성능 (training-data 기준)

| 클래스 | 탐지율 |
|--------|--------|
| normal (오탐률) | 10.3% |
| fault1 | 100% |
| fault2 | 100% |
| fault3 | 100% |

---

## 아두이노 설정

`motor_sensor.ino` 상단에서 수정:

```cpp
const char* SSID     = "WiFi이름";
const char* PASSWORD = "WiFi비밀번호";
const char* SERVER   = "PC_IP주소";   // ipconfig로 확인
const int   PORT     = 5000;
```

필요 라이브러리: `WiFiNINA`, `Arduino_LSM6DSOX`
