# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

모터 진동 센서 데이터(3축 가속도계) 수집 및 분석 프로젝트. 정상(normal)과 고장(fault1~3) 클래스 데이터를 CSV로 수집하고, 이상 탐지(Anomaly Detection) 방식으로 고장을 판별한다.

- 패키지명: `pesco-sojung`
- Python 3.14, 패키지 관리자: `uv`, 가상환경: `.venv`
- 샘플링 레이트: 200 Hz (200샘플 = 1초)

## 명령어

```bash
# 의존성 설치
uv add scikit-learn scipy seaborn pandas numpy matplotlib

# 이상 탐지 학습 및 평가 (메인 파이프라인)
uv run python anomaly_detection.py

# 탐색적 분석 스크립트
uv run python analyze_data.py      # 전체 클래스 통계 분석 + 파형 시각화
uv run python fft_analysis.py      # 단일 파일 FFT 주파수 분석
uv run python compare_signals.py   # 클래스 간 시간/주파수 도메인 비교
uv run python plot_sensor.py       # 단일 파일 3축 센서 플롯
```

## 파일 설명

| 파일 | 설명 |
|------|------|
| `feature_extraction.py` | CSV 파일 1개에서 33개 특징 추출 모듈. 시간 도메인(평균·표준편차·RMS·피크-피크·왜도·첨도) + 주파수 도메인(지배 주파수·크기, 저/중/고주파 에너지 비율) × 3축(X·Y·Z) |
| `anomaly_detection.py` | 이상 탐지 메인 파이프라인. 정상 데이터(80%)로 Isolation Forest 학습 → 전체 클래스 평가 → 혼동 행렬·클래스별 탐지율 시각화(`anomaly_detection_results.png`) |
| `analyze_data.py` | 전체 클래스 통계(평균·표준편차·최솟값·최댓값) 계산 후 `data_analysis_summary.csv` 저장. **주의: `d:/2026_1_plab_ws/...` 절대 경로 하드코딩** |
| `fft_analysis.py` | `training-data/normal/0000.csv` 단일 파일에 대해 X·Y·Z 축 FFT 분석 및 플롯 저장 |
| `compare_signals.py` | 클래스별 샘플 파일을 시간 도메인·주파수 도메인으로 비교 시각화 |
| `plot_sensor.py` | `training-data/normal/0000.csv` 3축 가속도 시계열 플롯 저장 |

## 데이터 구조

```
training-data/
├── normal/      # 정상 상태 (286개)
├── fault1/      # 고장 유형 1 (589개)
├── fault2/      # 고장 유형 2 (585개)
└── fault3/      # 고장 유형 3 (585개)
```

- CSV 포맷: 헤더 없음, 3열(X·Y·Z 가속도, 단위: g), 파일당 200샘플 고정
- `analyze_data.py`만 절대 경로 사용, 나머지는 현재 디렉토리 기준 상대 경로 `training-data/` 사용

## 아키텍처

```
CSV 파일
  └── feature_extraction.py   # 33개 특징 추출 (시간 + 주파수 도메인)
        └── anomaly_detection.py
              ├── 정상 데이터 80%로 Isolation Forest 학습
              ├── StandardScaler 정규화
              └── 전체 클래스 평가 + 시각화
```

**이상 탐지 전략**: 정상 데이터만으로 학습 → 범위 벗어나면 고장 판정 (One-Class 방식). fault3은 시간 도메인 통계만으론 정상과 유사하므로 주파수 도메인 특징(지배 주파수, 밴드 에너지)이 핵심.

FFT 처리: DC 제거(`signal - mean`) → `np.fft.rfft` → 단측 스펙트럼 보정(`mag[1:] * 2 / N`)
