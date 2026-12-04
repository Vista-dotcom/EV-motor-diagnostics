"""Reusable exploratory time-domain and conditional frequency-domain feature extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.dataset_adapter import BachaDataset, PaderbornRecording


def compute_time_domain_features(values: np.ndarray) -> dict[str, Any]:
    """
    Compute standard time-domain statistics on finite samples of a single channel.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)

    if n == 0:
        return {
            "sample_count": 0,
            "mean": None,
            "std": None,
            "rms": None,
            "min": None,
            "max": None,
            "peak_to_peak": None,
            "crest_factor": None,
            "skewness": None,
            "kurtosis": None,
        }

    mean_val = float(np.mean(finite))
    std_val = float(np.std(finite, ddof=0))
    rms_val = float(np.sqrt(np.mean(finite ** 2)))
    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    ptp_val = float(max_val - min_val)
    peak_abs = float(np.max(np.abs(finite)))
    crest_val = float(peak_abs / rms_val) if rms_val > 1e-12 else None

    if n >= 3 and std_val > 1e-12:
        skew_val = float(stats.skew(finite, bias=False))
    else:
        skew_val = None

    if n >= 4 and std_val > 1e-12:
        kurt_val = float(stats.kurtosis(finite, fisher=True, bias=False))
    else:
        kurt_val = None

    return {
        "sample_count": n,
        "mean": mean_val,
        "std": std_val,
        "rms": rms_val,
        "min": min_val,
        "max": max_val,
        "peak_to_peak": ptp_val,
        "crest_factor": crest_val,
        "skewness": skew_val,
        "kurtosis": kurt_val,
    }


def compute_frequency_domain_features(
    values: np.ndarray,
    sampling_rate_hz: float | None,
    min_samples: int = 64,
    min_fs_hz: float = 100.0,
) -> dict[str, Any]:
    """
    Compute FFT-based spectral features only when sampling rate and sample count support them.

    Explicitly blocks low-rate signals (e.g., 10 Hz Bacha ADC, 1 Hz bearing temperature)
    so misleading spectral artifacts are never generated.
    """
    if sampling_rate_hz is None or not np.isfinite(sampling_rate_hz) or sampling_rate_hz < min_fs_hz:
        return {
            "freq_features_computed": False,
            "freq_skip_reason": f"Sampling rate ({sampling_rate_hz} Hz) below {min_fs_hz} Hz threshold.",
            "dominant_freq_hz": None,
            "spectral_centroid_hz": None,
            "spectral_bandwidth_hz": None,
            "spectral_energy": None,
        }

    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size < min_samples:
        return {
            "freq_features_computed": False,
            "freq_skip_reason": f"Sample count ({finite.size}) below minimum {min_samples}.",
            "dominant_freq_hz": None,
            "spectral_centroid_hz": None,
            "spectral_bandwidth_hz": None,
            "spectral_energy": None,
        }

    centered = finite - np.mean(finite)
    if np.std(centered) <= 1e-12:
        return {
            "freq_features_computed": False,
            "freq_skip_reason": "Zero-variance signal.",
            "dominant_freq_hz": None,
            "spectral_centroid_hz": None,
            "spectral_bandwidth_hz": None,
            "spectral_energy": None,
        }

    window = np.hanning(centered.size)
    norm_factor = np.sum(window) / 2.0
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / sampling_rate_hz)
    mag = np.abs(spectrum) / max(norm_factor, 1e-12)
    power = mag ** 2

    # Exclude DC bin (index 0) for dominant frequency / centroid
    if freqs.size > 1:
        ac_freqs = freqs[1:]
        ac_power = power[1:]
    else:
        ac_freqs = freqs
        ac_power = power

    total_energy = float(np.sum(ac_power))
    if total_energy <= 1e-18:
        return {
            "freq_features_computed": False,
            "freq_skip_reason": "Negligible AC spectral energy.",
            "dominant_freq_hz": None,
            "spectral_centroid_hz": None,
            "spectral_bandwidth_hz": None,
            "spectral_energy": total_energy,
        }

    dom_idx = int(np.argmax(ac_power))
    dom_freq = float(ac_freqs[dom_idx])
    centroid = float(np.sum(ac_freqs * ac_power) / total_energy)
    bandwidth = float(np.sqrt(np.sum(((ac_freqs - centroid) ** 2) * ac_power) / total_energy))

    return {
        "freq_features_computed": True,
        "freq_skip_reason": "",
        "dominant_freq_hz": dom_freq,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_energy": total_energy,
    }


def extract_paderborn_features(recordings: list[PaderbornRecording]) -> pd.DataFrame:
    """
    Extract per-recording, per-channel features without combining incompatible sampling rates.
    """
    rows: list[dict[str, Any]] = []
    for rec in recordings:
        for ch_name, ch in rec.channels.items():
            t_feats = compute_time_domain_features(ch.values)
            f_feats = compute_frequency_domain_features(
                ch.values,
                sampling_rate_hz=ch.sampling_rate_hz,
                min_samples=64,
                min_fs_hz=100.0,
            )
            rows.append(
                {
                    "dataset": "paderborn_k001",
                    "recording_id": rec.recording_id,
                    "source_file": rec.source_file,
                    "operating_condition": rec.operating_condition,
                    "bearing_id": rec.bearing_id,
                    "label_or_class": "K001_HEALTHY",
                    "channel_name": ch_name,
                    "x_index_1based": ch.x_index_1based,
                    "sampling_rate_hz": round(ch.sampling_rate_hz, 3) if ch.sampling_rate_hz else None,
                    "unit": ch.unit if ch.unit else "unspecified_in_mat",
                    "is_calibrated_physical": True,
                    **t_feats,
                    **f_feats,
                }
            )
    return pd.DataFrame(rows)


def extract_bacha_features(ds: BachaDataset) -> pd.DataFrame:
    """
    Extract per-class, per-channel exploratory features on raw Bacha ADC codes.

    Frequency-domain features are intentionally disabled for 10 Hz uncalibrated ADC snapshots.
    """
    df = ds.dataframe
    rows: list[dict[str, Any]] = []

    for fdd_label, grp_df in df.groupby("FDD", sort=True):
        for ch in ds.adc_channels:
            vals = pd.to_numeric(grp_df[ch], errors="coerce").to_numpy(dtype=np.float64)
            t_feats = compute_time_domain_features(vals)
            rows.append(
                {
                    "dataset": "bacha_pmsm_raw_adc",
                    "recording_id": f"bacha_raw_{fdd_label}",
                    "source_file": ds.source_file,
                    "operating_condition": "15V_PMSM_inverter_10Hz_nominal",
                    "bearing_id": "N/A",
                    "label_or_class": str(fdd_label),
                    "channel_name": ch,
                    "x_index_1based": None,
                    "sampling_rate_hz": 10.0,
                    "unit": "raw_10bit_adc_code",
                    "is_calibrated_physical": False,
                    **t_feats,
                    "freq_features_computed": False,
                    "freq_skip_reason": "10 Hz uncalibrated ADC snapshots; spectral features omitted.",
                    "dominant_freq_hz": None,
                    "spectral_centroid_hz": None,
                    "spectral_bandwidth_hz": None,
                    "spectral_energy": None,
                }
            )
    return pd.DataFrame(rows)


def extract_prototype_features(proto: dict[str, Any]) -> pd.DataFrame:
    """Extract exploratory summary features for the synthetic prototype healthy dataset."""
    df = proto["dataframe"]
    rows: list[dict[str, Any]] = []
    channels = [
        ("rpm", "RPM"),
        ("vibration_rms_g", "g"),
        ("temperature_c", "degC"),
        ("voltage_v", "V"),
        ("current_a", "A"),
    ]
    for ch_name, unit in channels:
        vals = pd.to_numeric(df[ch_name], errors="coerce").to_numpy(dtype=np.float64)
        t_feats = compute_time_domain_features(vals)
        rows.append(
            {
                "dataset": "prototype_synthetic_healthy",
                "recording_id": "prototype_healthy_500",
                "source_file": proto["source_file"],
                "operating_condition": "synthetic_healthy_baseline",
                "bearing_id": "N/A",
                "label_or_class": "SYNTHETIC_HEALTHY",
                "channel_name": ch_name,
                "x_index_1based": None,
                "sampling_rate_hz": 1.0,
                "unit": unit,
                "is_calibrated_physical": False,
                **t_feats,
                "freq_features_computed": False,
                "freq_skip_reason": "1 Hz synthetic Gaussian baseline; spectral features not physically meaningful.",
                "dominant_freq_hz": None,
                "spectral_centroid_hz": None,
                "spectral_bandwidth_hz": None,
                "spectral_energy": None,
            }
        )
    return pd.DataFrame(rows)
