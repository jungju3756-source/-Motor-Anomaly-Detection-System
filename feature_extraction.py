import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

SAMPLING_RATE = 200  # Hz


def _time_features(signal, prefix):
    return {
        f"{prefix}_mean":      np.mean(signal),
        f"{prefix}_std":       np.std(signal),
        f"{prefix}_rms":       np.sqrt(np.mean(signal ** 2)),
        f"{prefix}_peak2peak": np.max(signal) - np.min(signal),
        f"{prefix}_skew":      skew(signal),
        f"{prefix}_kurtosis":  kurtosis(signal),
    }


def _freq_features(signal, prefix, sr=SAMPLING_RATE):
    n = len(signal)
    signal = signal - np.mean(signal)  # DC 제거

    freqs = np.fft.rfftfreq(n, d=1 / sr)
    mag = np.abs(np.fft.rfft(signal)) / n
    mag[1:] *= 2  # 단측 스펙트럼 보정

    # 지배 주파수 (DC 제외)
    dom_idx = np.argmax(mag[1:]) + 1

    total_energy = np.sum(mag ** 2) + 1e-10
    return {
        f"{prefix}_dom_freq":    freqs[dom_idx],
        f"{prefix}_dom_mag":     mag[dom_idx],
        f"{prefix}_energy_low":  np.sum(mag[freqs <= 20] ** 2) / total_energy,
        f"{prefix}_energy_mid":  np.sum(mag[(freqs > 20) & (freqs <= 60)] ** 2) / total_energy,
        f"{prefix}_energy_high": np.sum(mag[freqs > 60] ** 2) / total_energy,
    }


def extract_features(file_path):
    """CSV 파일 1개에서 시간/주파수 도메인 특징 추출. (헤더 없음, X Y Z 3열)"""
    df = pd.read_csv(file_path, header=None, names=["X", "Y", "Z"])
    features = {}
    for axis in ["X", "Y", "Z"]:
        sig = df[axis].values.astype(float)
        features.update(_time_features(sig, axis))
        features.update(_freq_features(sig, axis))
    return features  # dict, 33개 특징
