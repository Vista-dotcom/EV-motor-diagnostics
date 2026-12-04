"""Safe, provenance-preserving dataset adapters for Paderborn, Bacha, and Prototype datasets."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io as sio

from src.config import DATA_DIR, HEALTHY_DATA_FILE, REQUIRED_FIELDS

ORIGINAL_PADERBORN_DIR = DATA_DIR / "original" / "paderborn"
ORIGINAL_BACHA_CSV = DATA_DIR / "original" / "bacha" / "dataset CSV.csv"
RESEARCH_DIR = DATA_DIR / "research"

PADERBORN_FILENAME_RE = re.compile(
    r"^(?P<speed_code>N\d{2})_(?P<torque_code>M\d{2})_(?P<force_code>F\d{2})_(?P<bearing_id>[A-Za-z0-9]+)_(?P<seq>\d+)$"
)

SPEED_CODE_RPM = {"N09": 900, "N15": 1500}
TORQUE_CODE_NM = {"M01": 0.1, "M07": 0.7}
FORCE_CODE_N = {"F04": 400, "F10": 1000}

BACHA_RAW_COLUMNS = ["Ia", "Ib", "VDC", "IDC", "T1", "T2", "T3", "VD", "FDD"]
BACHA_ADC_CHANNELS = ["Ia", "Ib", "VDC", "IDC", "T1", "T2", "T3", "VD"]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_mat_scalar_str(value: Any) -> str:
    """Safely extract a scalar string from a scipy.io mat_struct attribute."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    arr = np.asarray(value)
    if arr.size == 0:
        return ""
    if arr.dtype.kind in {"U", "S"}:
        return str(arr.flat[0]).strip()
    if arr.dtype == object:
        item = arr.flat[0]
        return _extract_mat_scalar_str(item)
    return str(arr.flat[0]).strip()


def _extract_mat_int(value: Any) -> int | None:
    """Safely extract a scalar integer from a MATLAB field."""
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return int(arr.flat[0])


def parse_paderborn_filename(filename: str) -> dict[str, Any]:
    """Parse Paderborn operating condition and bearing identifier tokens from filename."""
    stem = Path(filename).stem
    match = PADERBORN_FILENAME_RE.match(stem)
    if not match:
        return {
            "recording_id": stem,
            "operating_condition": "UNKNOWN",
            "bearing_id": "UNKNOWN",
            "speed_code": None,
            "torque_code": None,
            "force_code": None,
            "nominal_speed_rpm": None,
            "nominal_torque_nm": None,
            "nominal_force_n": None,
            "sequence_suffix": None,
        }
    gd = match.groupdict()
    return {
        "recording_id": stem,
        "operating_condition": f"{gd['speed_code']}_{gd['torque_code']}_{gd['force_code']}",
        "bearing_id": gd["bearing_id"],
        "speed_code": gd["speed_code"],
        "torque_code": gd["torque_code"],
        "force_code": gd["force_code"],
        "nominal_speed_rpm": SPEED_CODE_RPM.get(gd["speed_code"]),
        "nominal_torque_nm": TORQUE_CODE_NM.get(gd["torque_code"]),
        "nominal_force_n": FORCE_CODE_N.get(gd["force_code"]),
        "sequence_suffix": int(gd["seq"]),
    }


@dataclass
class PaderbornChannel:
    """Single Paderborn signal paired with its native X timebase."""

    channel_name: str
    x_index_1based: int
    time: np.ndarray
    values: np.ndarray
    sample_count: int
    time_length: int
    dt_median_s: float | None
    sampling_rate_hz: float | None
    unit: str
    raster: str
    device: str
    raw_shape: tuple[int, ...]


@dataclass
class PaderbornRecording:
    """Container for one Paderborn MATLAB recording without cross-rate resampling."""

    recording_id: str
    source_file: str
    source_path: str
    sha256: str
    operating_condition: str
    bearing_id: str
    nominal_speed_rpm: int | None
    nominal_torque_nm: float | None
    nominal_force_n: int | None
    sequence_suffix: int | None
    struct_key: str
    struct_fields: list[str]
    timebases: dict[int, dict[str, Any]]
    channels: dict[str, PaderbornChannel]


def load_paderborn_recording(
    file_path: str | Path,
    include_sha256: bool = True,
) -> PaderbornRecording:
    """
    Load one Paderborn .mat recording, preserving native X timebases via Y(i).XIndex.

    Does not assume equal channel lengths and does not resample/interpolate signals.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Paderborn MAT file not found: {path}")

    mat = sio.loadmat(str(path), squeeze_me=False, struct_as_record=False)
    data_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not data_keys:
        raise ValueError(f"No data struct found in MAT file: {path.name}")

    struct_key = data_keys[0]
    rec_obj = mat[struct_key]
    if isinstance(rec_obj, np.ndarray) and rec_obj.size > 0:
        rec = rec_obj.flat[0]
    else:
        rec = rec_obj

    struct_fields = list(getattr(rec, "_fieldnames", []))
    if "X" not in struct_fields or "Y" not in struct_fields:
        raise ValueError(f"MAT struct {struct_key} missing X or Y fields in {path.name}")

    # Read X timebases (1-based indexing in MATLAB Y(i).XIndex)
    x_arr = np.asarray(rec.X).ravel()
    timebases: dict[int, dict[str, Any]] = {}
    for idx0, xi in enumerate(x_arr):
        x_idx_1based = idx0 + 1
        t_raw = np.asarray(getattr(xi, "Data", np.array([]))).ravel().astype(np.float64)
        diffs = np.diff(t_raw) if t_raw.size > 1 else np.array([], dtype=np.float64)
        finite_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        dt_med = float(np.median(finite_diffs)) if finite_diffs.size > 0 else None
        fs_hz = float(1.0 / dt_med) if (dt_med is not None and dt_med > 0) else None
        timebases[x_idx_1based] = {
            "x_index_1based": x_idx_1based,
            "name": _extract_mat_scalar_str(getattr(xi, "Name", "")),
            "unit": _extract_mat_scalar_str(getattr(xi, "Unit", "")),
            "raster": _extract_mat_scalar_str(getattr(xi, "Raster", "")),
            "time": t_raw,
            "length": int(t_raw.size),
            "dt_median_s": dt_med,
            "sampling_rate_hz": fs_hz,
        }

    # Read Y signal channels and bind each to its native X timebase via XIndex
    y_arr = np.asarray(rec.Y).ravel()
    channels: dict[str, PaderbornChannel] = {}
    for yi in y_arr:
        ch_name = _extract_mat_scalar_str(getattr(yi, "Name", "")) or "unnamed_channel"
        x_idx = _extract_mat_int(getattr(yi, "XIndex", None))
        raw_data = np.asarray(getattr(yi, "Data", np.array([])))
        values = raw_data.ravel().astype(np.float64)

        tb = timebases.get(x_idx) if x_idx is not None else None
        t_vec = tb["time"] if tb is not None else np.array([], dtype=np.float64)

        channels[ch_name] = PaderbornChannel(
            channel_name=ch_name,
            x_index_1based=x_idx if x_idx is not None else -1,
            time=t_vec,
            values=values,
            sample_count=int(values.size),
            time_length=int(t_vec.size),
            dt_median_s=tb["dt_median_s"] if tb is not None else None,
            sampling_rate_hz=tb["sampling_rate_hz"] if tb is not None else None,
            unit=_extract_mat_scalar_str(getattr(yi, "Unit", "")),
            raster=_extract_mat_scalar_str(getattr(yi, "Raster", "")),
            device=_extract_mat_scalar_str(getattr(yi, "Device", "")),
            raw_shape=tuple(raw_data.shape),
        )

    meta = parse_paderborn_filename(path.name)
    return PaderbornRecording(
        recording_id=meta["recording_id"],
        source_file=path.name,
        source_path=str(path),
        sha256=compute_sha256(path) if include_sha256 else "",
        operating_condition=meta["operating_condition"],
        bearing_id=meta["bearing_id"],
        nominal_speed_rpm=meta["nominal_speed_rpm"],
        nominal_torque_nm=meta["nominal_torque_nm"],
        nominal_force_n=meta["nominal_force_n"],
        sequence_suffix=meta["sequence_suffix"],
        struct_key=struct_key,
        struct_fields=struct_fields,
        timebases=timebases,
        channels=channels,
    )


def load_paderborn_directory(
    dir_path: str | Path = ORIGINAL_PADERBORN_DIR,
    include_sha256: bool = True,
) -> list[PaderbornRecording]:
    """Load all Paderborn .mat recordings from a directory sorted by filename."""
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"Paderborn directory not found: {root}")
    mat_files = sorted(root.glob("*.mat"))
    return [load_paderborn_recording(p, include_sha256=include_sha256) for p in mat_files]


@dataclass
class BachaDataset:
    """Container for the original Bacha raw ADC CSV with strict provenance."""

    dataframe: pd.DataFrame
    source_file: str
    source_path: str
    sha256: str
    row_count: int
    raw_columns: list[str]
    adc_channels: list[str]
    label_column: str
    provenance_notes: dict[str, Any] = field(default_factory=dict)


def load_bacha_raw_csv(
    file_path: str | Path = ORIGINAL_BACHA_CSV,
    include_sha256: bool = True,
) -> BachaDataset:
    """
    Load the original Bacha raw CSV preserving exact ADC counts, FDD labels, and row order.

    Does NOT apply questionable conversion formulas or treat ADC counts as volts/amps/Celsius.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Bacha raw CSV not found: {path}")

    raw_df = pd.read_csv(path)
    missing_cols = [c for c in BACHA_RAW_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Expected original Bacha raw columns {BACHA_RAW_COLUMNS}; missing {missing_cols}. "
            "Do not pass converted CSV variants to load_bacha_raw_csv."
        )

    # Preserve exact original columns and row order; attach non-destructive provenance
    df = raw_df[BACHA_RAW_COLUMNS].copy()
    df["FDD"] = df["FDD"].astype(str).str.strip()
    df["source_row"] = np.arange(len(df), dtype=np.int64)
    df["source_file"] = path.name

    return BachaDataset(
        dataframe=df,
        source_file=path.name,
        source_path=str(path),
        sha256=compute_sha256(path) if include_sha256 else "",
        row_count=int(len(df)),
        raw_columns=list(BACHA_RAW_COLUMNS),
        adc_channels=list(BACHA_ADC_CHANNELS),
        label_column="FDD",
        provenance_notes={
            "units_status": "raw_10bit_adc_codes_uncalibrated",
            "physical_unit_conversion_applied": False,
            "native_timestamp_column_present": False,
            "assumed_nominal_sampling_hz_from_ino": 10.0,
            "sampling_rate_evidence": "dataAcq.ino delay(100) -> ~10 Hz nominal (not timestamped in CSV)",
        },
    )


def load_prototype_healthy_csv(
    file_path: str | Path = HEALTHY_DATA_FILE,
    include_sha256: bool = True,
) -> dict[str, Any]:
    """Load the existing synthetic prototype healthy baseline CSV with provenance."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Prototype healthy CSV not found: {path}")

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Prototype CSV missing required columns: {missing}")

    return {
        "dataframe": df,
        "source_file": path.name,
        "source_path": str(path),
        "sha256": compute_sha256(path) if include_sha256 else "",
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "origin": "synthetic",
        "validated_against_real_motor": False,
    }
