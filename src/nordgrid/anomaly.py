"""Grid stress anomaly detection (residual Z-score + EWMA) and PSI feature drift monitor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AnomalyEvent:
    """Single detected grid anomaly assessment."""

    index: int
    severity: str  # "normal" | "warning" | "critical"
    score: float
    residual_mw: float
    reason: str


class GridAnomalyDetector:
    """Dual-signal detector combining standardized point residuals and EWMA shift tracking."""

    def __init__(
        self,
        warning_z: float = 4.0,
        critical_z: float = 5.0,
        ewma_lambda: float = 0.28,
        ewma_z: float = 4.2,
    ) -> None:
        self.warning_z = warning_z
        self.critical_z = critical_z
        self.ewma_lambda = ewma_lambda
        self.ewma_z = ewma_z
        self.residual_std: float = 125.0
        self.ewma_std: float = 95.0

    def fit(self, y_calib: np.ndarray, y_pred_calib: np.ndarray) -> "GridAnomalyDetector":
        residuals = np.asarray(y_calib, dtype=float) - np.asarray(y_pred_calib, dtype=float)
        mad_sigma = float(np.median(np.abs(residuals - np.median(residuals))) * 1.4826)
        std_sigma = float(np.std(residuals))
        self.residual_std = max(25.0, max(std_sigma, mad_sigma))

        # Estimate empirical EWMA std directly from calibration residuals so autocorrelation
        # in normal load dynamics is accounted for without false alarms.
        ewma_series = np.zeros(len(residuals), dtype=float)
        ew = 0.0
        for i, r in enumerate(residuals):
            ew = self.ewma_lambda * float(r) + (1.0 - self.ewma_lambda) * ew
            ewma_series[i] = ew
        ew_std = float(np.std(ewma_series))
        self.ewma_std = max(20.0, ew_std)
        return self

    def detect(self, residuals_mw: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[AnomalyEvent]]:
        """Score residual sequence and return (binary_flags, anomaly_scores, event_list)."""
        res = np.asarray(residuals_mw, dtype=float)
        sigma = self.residual_std
        ewma_sigma = self.ewma_std

        flags = np.zeros(len(res), dtype=int)
        scores = np.zeros(len(res), dtype=float)
        events: list[AnomalyEvent] = []

        ewma = 0.0
        for idx, r in enumerate(res):
            z_point = abs(r) / sigma
            ewma = self.ewma_lambda * r + (1.0 - self.ewma_lambda) * ewma
            z_ewma = abs(ewma) / ewma_sigma

            score = max(z_point, z_ewma)
            scores[idx] = round(float(score), 3)

            if z_point >= self.critical_z:
                severity = "critical"
                flags[idx] = 1
                direction = "surge" if r > 0 else "drop"
                reason = f"Sharp grid load {direction} ({r:+.0f} MW, |z|={z_point:.1f})"
            elif z_point >= self.warning_z or z_ewma >= self.ewma_z:
                severity = "warning"
                flags[idx] = 1
                reason = (
                    f"Sustained EWMA imbalance (z_ewma={z_ewma:.1f})"
                    if z_ewma >= self.ewma_z
                    else f"Elevated forecast residual ({r:+.0f} MW, |z|={z_point:.1f})"
                )
            else:
                severity = "normal"
                reason = "Within nominal operating envelope"

            if flags[idx] == 1:
                events.append(
                    AnomalyEvent(
                        index=idx,
                        severity=severity,
                        score=round(float(score), 2),
                        residual_mw=round(float(r), 1),
                        reason=reason,
                    )
                )

        return flags, scores, events


def evaluate_anomaly_detection(y_true_flags: np.ndarray, y_pred_flags: np.ndarray) -> dict[str, float]:
    """Compute Precision, Recall, F1, and alert counts on binary anomaly labels."""
    yt = np.asarray(y_true_flags, dtype=int) > 0
    yp = np.asarray(y_pred_flags, dtype=int) > 0

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> dict[str, object]:
    """Compute Population Stability Index (PSI) between reference and target distributions."""
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)

    edges = np.quantile(exp_arr, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return {"psi": 0.0, "status": "stable"}

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(1, len(exp_arr)), eps, None)
    act_pct = np.clip(act_counts / max(1, len(act_arr)), eps, None)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    psi = max(0.0, psi)

    if psi >= 0.25:
        status = "drift"
    elif psi >= 0.10:
        status = "moderate_shift"
    else:
        status = "stable"

    return {"psi": round(psi, 4), "status": status}
