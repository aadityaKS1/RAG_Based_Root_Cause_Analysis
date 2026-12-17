"""Rolling-z-score anomaly detection and incident grouping."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

DEFAULT_WINDOW = 60
DEFAULT_THETA = 3.0
DEFAULT_MIN_COLUMNS = 3
DEFAULT_GAP_SECONDS = 60


@dataclass
class Incident:
    t_start: int
    t_end: int
    affected_services: list[str]
    affected_columns: list[str]

    def retrieval_window(self, buffer_seconds: int) -> tuple[int, int]:
        if buffer_seconds < 0:
            raise ValueError("buffer_seconds cannot be negative")
        return self.t_start-buffer_seconds, self.t_end+buffer_seconds


def rolling_zscore(series: pd.Series, window: int = DEFAULT_WINDOW) -> pd.Series:
    if window < 3:
        raise ValueError("window must be at least 3")
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    prior = values.shift(1)
    min_periods = max(3, window // 2)
    mean = prior.rolling(window=window, min_periods=min_periods).mean()
    std = prior.rolling(window=window, min_periods=min_periods).std()
    delta = values - mean
    z = delta / std.replace(0, np.nan)
    # A constant historical baseline should flag a real change, not hide it.
    z = z.mask((std == 0) & (delta != 0), np.sign(delta) * 50.0)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def detect_anomalous_points(df: pd.DataFrame, time_col: str = "time",
                            window: int = DEFAULT_WINDOW, theta: float = DEFAULT_THETA,
                            exclude_cols: tuple[str, ...] = (),
                            min_columns: int = DEFAULT_MIN_COLUMNS) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Telemetry dataframe is empty")
    if time_col not in df.columns:
        raise ValueError(f"Missing time column {time_col!r}")
    if window < 3 or theta <= 0 or min_columns < 1:
        raise ValueError("Invalid detector parameters")
    times = pd.to_numeric(df[time_col], errors="coerce")
    if times.isna().any():
        raise ValueError("Time column contains non-numeric or missing values")
    metric_cols = [c for c in df.columns if c != time_col and c not in exclude_cols]
    if not metric_cols:
        raise ValueError("No metric columns found")
    z_data = {f"{c}_z": rolling_zscore(df[c], window) for c in metric_cols}
    result = pd.concat([times.rename(time_col), pd.DataFrame(z_data, index=df.index)], axis=1)
    z_cols = list(z_data)
    exceed = result[z_cols].abs() > theta
    result["n_triggering"] = exceed.sum(axis=1)
    result["is_anomaly"] = result["n_triggering"] >= min_columns
    result["anomaly_columns"] = exceed.apply(
        lambda row: [metric_cols[i] for i, flag in enumerate(row) if flag], axis=1)
    return result


def _service_from_column(column: str) -> str:
    for suffix in ("_latency-90", "_latency", "_workload", "_error",
                   "_cpu", "_mem", "_disk", "_load"):
        if column.endswith(suffix):
            return column[:-len(suffix)]
    return column.rsplit("_", 1)[0] if "_" in column else column


def _build_incident(start, end, columns):
    return Incident(int(start), int(end),
                    sorted({_service_from_column(c) for c in columns}),
                    sorted(columns))


def form_incidents(z_scores: pd.DataFrame, time_col: str = "time",
                   gap_seconds: int = DEFAULT_GAP_SECONDS) -> list[Incident]:
    if gap_seconds < 0:
        raise ValueError("gap_seconds cannot be negative")
    required = {time_col, "is_anomaly", "anomaly_columns"}
    if not required.issubset(z_scores.columns):
        raise ValueError(f"Missing required columns: {sorted(required-set(z_scores.columns))}")
    flagged = z_scores[z_scores["is_anomaly"]].sort_values(time_col)
    if flagged.empty:
        return []
    incidents = []
    start = end = flagged.iloc[0][time_col]
    columns = set(flagged.iloc[0]["anomaly_columns"])
    for _, row in flagged.iloc[1:].iterrows():
        timestamp = row[time_col]
        if timestamp - end <= gap_seconds:
            end = timestamp
            columns.update(row["anomaly_columns"])
        else:
            incidents.append(_build_incident(start, end, columns))
            start = end = timestamp
            columns = set(row["anomaly_columns"])
    incidents.append(_build_incident(start, end, columns))
    return incidents


def evaluate_against_ground_truth(incidents, inject_time, tolerance_seconds=120):
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds cannot be negative")
    if not incidents:
        return {"detected": False, "delay_seconds": None, "n_incidents": 0}
    best = min(incidents, key=lambda item: abs(item.t_start-inject_time))
    delay = best.t_start-inject_time
    detected = (abs(delay) <= tolerance_seconds or
                best.t_start <= inject_time <= best.t_end)
    return {"detected": detected, "delay_seconds": delay,
            "n_incidents": len(incidents), "matched_incident": best}
