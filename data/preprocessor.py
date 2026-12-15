"""
Metrics Preprocessing and Windowing for CostAware-PAS.

Conforms strictly to Section III.B and III.C of the research paper:
- Missing samples interpolated over short gaps.
- Extreme outliers clipped.
- Zero-leakage Min-Max normalization fitted strictly on the training partition.
- Sliding window sequence construction: W = 20 steps (5 min) input -> H = 4 steps (1 min) target.
- Chronological split: 70% training, 15% validation, 15% test.
- Supports persisting/loading scaler statistics (JSON) for live K8s controller inference.
"""

import json
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import pandas as pd


class TelemetryPreprocessor:
    FEATURE_COLUMNS = ["cpu", "mem", "net", "queue"]

    def __init__(self, window_size: int = 20, horizon: int = 4):
        self.window_size = window_size
        self.horizon = horizon
        self.min_vals: Optional[np.ndarray] = None
        self.max_vals: Optional[np.ndarray] = None
        self.is_fitted = False

    def clean_and_interpolate(self, series: np.ndarray, clip_percentile: float = 99.5) -> np.ndarray:
        """
        Interpolates short NaN gaps and clips extreme outliers.
        """
        cleaned = np.asarray(series, dtype=np.float64).copy()
        nans = np.isnan(cleaned)
        if np.any(nans):
            if np.all(nans):
                cleaned[:] = 0.0
            else:
                indices = np.arange(len(cleaned))
                cleaned[nans] = np.interp(indices[nans], indices[~nans], cleaned[~nans])

        # Clip extreme outliers
        high_val = np.percentile(cleaned, clip_percentile)
        cleaned = np.clip(cleaned, a_min=0.0, a_max=high_val)
        return cleaned

    def fit_normalizer(self, train_data: np.ndarray):
        """
        Calculates min and max statistics strictly on the training portion.
        Shape of train_data: (N_train, 4)
        """
        self.min_vals = np.min(train_data, axis=0).astype(np.float64)
        self.max_vals = np.max(train_data, axis=0).astype(np.float64)
        # Prevent division by zero if signal is constant
        eps = 1e-6
        self.max_vals = np.maximum(self.max_vals, self.min_vals + eps)
        self.is_fitted = True

    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        Min-max normalizes data to [0, 1] using training statistics.
        Supports 2D (N, F) or 3D (B, W, F) arrays.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted on training data yet!")
        return (data - self.min_vals) / (self.max_vals - self.min_vals)

    def inverse_transform(self, normalized_data: np.ndarray) -> np.ndarray:
        """
        Reverses min-max normalization back to physical units.
        Can handle 2D (N, 4) or 3D (N, H, 4) arrays.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted!")
        return normalized_data * (self.max_vals - self.min_vals) + self.min_vals

    def save_scaler(self, path: str = "models/scaler_params.json"):
        """Persists fitted min/max statistics for online K8s controller inference."""
        if not self.is_fitted:
            raise ValueError("Cannot save scaler before fitting.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "window_size": self.window_size,
            "horizon": self.horizon,
            "features": self.FEATURE_COLUMNS,
            "min_vals": self.min_vals.tolist(),
            "max_vals": self.max_vals.tolist(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_scaler(cls, path: str = "models/scaler_params.json") -> "TelemetryPreprocessor":
        """Loads persisted min/max statistics for online K8s controller inference."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(
            window_size=int(payload.get("window_size", 20)),
            horizon=int(payload.get("horizon", 4)),
        )
        obj.min_vals = np.array(payload["min_vals"], dtype=np.float64)
        obj.max_vals = np.array(payload["max_vals"], dtype=np.float64)
        obj.is_fitted = True
        return obj

    @staticmethod
    def load_from_csv(csv_path: str) -> Dict[str, np.ndarray]:
        """
        Loads real Prometheus telemetry exported by telemetry/collect_telemetry.py.
        Expects columns: cpu, mem, net, queue.
        """
        df = pd.read_csv(csv_path)
        missing = [c for c in TelemetryPreprocessor.FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"CSV {csv_path} is missing required columns: {missing}")

        return {
            col: df[col].to_numpy(dtype=np.float64)
            for col in TelemetryPreprocessor.FEATURE_COLUMNS
        }

    def create_sliding_windows(
        self, data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates sliding window pairs (X_t, Y_t):
          X_t: history window of length W = 20 steps
          Y_t: forecast window of length H = 4 steps
        """
        num_samples = len(data) - self.window_size - self.horizon + 1
        if num_samples <= 0:
            raise ValueError(
                f"Not enough samples ({len(data)}) for window_size={self.window_size} "
                f"and horizon={self.horizon}. Need at least {self.window_size + self.horizon}."
            )
        X = []
        Y = []
        for i in range(num_samples):
            X.append(data[i : i + self.window_size])
            Y.append(data[i + self.window_size : i + self.window_size + self.horizon])
        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

    def prepare_dataset(
        self, raw_data_dict: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        End-to-end pipeline:
        1. Aligns signals: xt = [cpu, mem, net, queue]
        2. Chronological split: 70% train, 15% val, 15% test
        3. Fits normalization on train split only
        4. Creates sliding sequences (W=20, H=4)
        """
        cpu = self.clean_and_interpolate(raw_data_dict["cpu"])
        mem = self.clean_and_interpolate(raw_data_dict["mem"])
        net = self.clean_and_interpolate(raw_data_dict["net"])
        queue = self.clean_and_interpolate(raw_data_dict["queue"])

        raw_features = np.column_stack([cpu, mem, net, queue])
        total_len = len(raw_features)

        train_end = int(0.70 * total_len)
        val_end = int(0.85 * total_len)

        train_raw = raw_features[:train_end]
        val_raw = raw_features[train_end:val_end]
        test_raw = raw_features[val_end:]

        # Fit normalizer strictly on training data
        self.fit_normalizer(train_raw)

        train_norm = self.transform(train_raw)
        val_norm = self.transform(val_raw)
        test_norm = self.transform(test_raw)

        X_train, y_train = self.create_sliding_windows(train_norm)
        X_val, y_val = self.create_sliding_windows(val_norm)
        X_test, y_test = self.create_sliding_windows(test_norm)

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "test_raw_full": test_raw,
            "preprocessor": self,
        }
