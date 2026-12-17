"""Service-aware rolling-z-score anomaly detection and incident grouping."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import numpy as np
import pandas as pd

DEFAULT_WINDOW = 60
DEFAULT_THETA = 3.0
DEFAULT_MIN_COLUMNS = 1
DEFAULT_GAP_SECONDS = 60

# RCAEval simplified telemetry suffixes and common metric families.
_SIMPLE_SUFFIXES = (
    "_latency-99", "_latency-95", "_latency-90", "_latency-50",
    "_workload", "_error", "_cpu", "_mem", "_disk", "_load",
)
_CONTAINER_MARKERS = ("_container-", "_istio-", "_node-")


@dataclass
class Incident:
    t_start: int
    t_end: int
    affected_services: list[str]
    affected_columns: list[str]
    severity: float = 0.0
    n_points: int = 0

    def retrieval_window(self, buffer_seconds: int) -> tuple[int, int]:
        if buffer_seconds < 0:
            raise ValueError("buffer_seconds cannot be negative")
        return self.t_start - buffer_seconds, self.t_end + buffer_seconds


def service_from_metric(column: str) -> str:
    """Extract service identity from simplified or full RCAEval metric names."""
    name = str(column)
    for marker in _CONTAINER_MARKERS:
        if marker in name:
            prefix = name.split(marker, 1)[0]
            if marker == "_node-":
                return f"node:{prefix}"
            return prefix
    for suffix in _SIMPLE_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    # Generic fallback: retain all but the final metric token.
    return name.rsplit("_", 1)[0] if "_" in name else name


def metric_family(column: str) -> str:
    """Map detailed metric names to a stable, label-free metric family."""
    name = str(column).lower()
    if "_container-spec-cpu-" in name:
        return "cpu_config"
    if "_container-cpu-" in name or name.endswith("_cpu"):
        return "cpu"
    if "_container-memory-" in name or "_container-spec-memory-" in name or name.endswith("_mem"):
        return "memory"
    if "_istio-latency-" in name or "_latency-" in name or name.endswith("_latency"):
        return "latency"
    if "_istio-request-" in name or "request-total" in name:
        return "requests"
    if "_istio-bytes-" in name or "bytes-" in name:
        return "network_bytes"
    if "_node-cpu-" in name:
        return "node_cpu"
    if "_node-memory-" in name:
        return "node_memory"
    if "_node-disk-" in name:
        return "node_disk"
    if name.endswith("_workload"):
        return "workload"
    if name.endswith("_disk"):
        return "disk"
    if name.endswith("_load"):
        return "load"
    if name.endswith("_error"):
        return "error"
    return name.rsplit("_", 1)[-1]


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
    # A constant historical baseline should flag a genuine change.
    z = z.mask((std == 0) & (delta != 0), np.sign(delta) * 50.0)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def detect_anomalous_points(
    df: pd.DataFrame,
    time_col: str = "time",
    window: int = DEFAULT_WINDOW,
    theta: float = DEFAULT_THETA,
    exclude_cols: tuple[str, ...] = (),
    min_columns: int = DEFAULT_MIN_COLUMNS,
) -> pd.DataFrame:
    """Return per-timestamp z-scores and metric-level anomaly flags."""
    if df.empty:
        raise ValueError("Telemetry dataframe is empty")
    if time_col not in df.columns:
        raise ValueError(f"Missing time column {time_col!r}")
    if window < 3 or theta <= 0 or min_columns < 1:
        raise ValueError("Invalid detector parameters")

    times = pd.to_numeric(df[time_col], errors="coerce")
    if times.isna().any() or not np.isfinite(times.to_numpy(dtype=float)).all():
        raise ValueError("Time column contains non-numeric, missing, or infinite values")

    metric_cols = [
        c for c in df.columns
        if c != time_col and c not in exclude_cols
        and pd.to_numeric(df[c], errors="coerce").notna().any()
    ]
    if not metric_cols:
        raise ValueError("No numeric metric columns found")

    z_data = {f"{c}_z": rolling_zscore(df[c], window) for c in metric_cols}
    result = pd.concat(
        [times.rename(time_col), pd.DataFrame(z_data, index=df.index)], axis=1
    )
    z_cols = list(z_data)
    exceed = result[z_cols].abs() > theta
    result["n_triggering"] = exceed.sum(axis=1).astype(int)
    result["is_anomaly"] = result["n_triggering"] >= min_columns
    result["anomaly_columns"] = exceed.apply(
        lambda row: [metric_cols[i] for i, flag in enumerate(row) if flag], axis=1
    )
    return result


def _build_incident(start: float, end: float, columns: set[str],
                    severity: float, n_points: int, service: str) -> Incident:
    return Incident(
        int(start), int(end), [service], sorted(columns),
        float(severity), int(n_points),
    )


def form_incidents(
    z_scores: pd.DataFrame,
    time_col: str = "time",
    gap_seconds: int = DEFAULT_GAP_SECONDS,
) -> list[Incident]:
    """Group anomalies independently by service, not across the whole system.

    A service's anomalous timestamps are grouped only with other timestamps
    containing anomalies for that same service. This prevents unrelated
    services and node metrics from being merged into one giant incident.
    """
    if gap_seconds < 0:
        raise ValueError("gap_seconds cannot be negative")
    required = {time_col, "is_anomaly", "anomaly_columns"}
    if not required.issubset(z_scores.columns):
        raise ValueError(f"Missing required columns: {sorted(required-set(z_scores.columns))}")

    flagged = z_scores.loc[z_scores["is_anomaly"]].sort_values(time_col)
    if flagged.empty:
        return []

    service_events: dict[str, dict[float, set[str]]] = {}
    for _, row in flagged.iterrows():
        timestamp = float(row[time_col])
        columns = row["anomaly_columns"] or []
        by_service: dict[str, set[str]] = {}
        for column in columns:
            by_service.setdefault(service_from_metric(column), set()).add(column)
        for service, metric_set in by_service.items():
            service_events.setdefault(service, {}).setdefault(timestamp, set()).update(metric_set)

    incidents: list[Incident] = []
    for service in sorted(service_events):
        events = service_events[service]
        timestamps = sorted(events)
        if not timestamps:
            continue

        start = end = timestamps[0]
        columns = set(events[start])
        point_scores: list[float] = []

        def score_at(timestamp: float, active_columns: set[str]) -> float:
            values = []
            for column in active_columns:
                z_col = f"{column}_z"
                if z_col in z_scores.columns:
                    vals = z_scores.loc[z_scores[time_col] == timestamp, z_col]
                    if not vals.empty:
                        value = abs(float(vals.iloc[0]))
                        if np.isfinite(value):
                            values.append(value)
            return max(values, default=0.0)

        point_scores.append(score_at(start, columns))
        n_points = 1

        for timestamp in timestamps[1:]:
            if timestamp - end <= gap_seconds:
                end = timestamp
                columns.update(events[timestamp])
                point_scores.append(score_at(timestamp, events[timestamp]))
                n_points += 1
            else:
                incidents.append(_build_incident(
                    start, end, columns,
                    float(np.mean(point_scores)) if point_scores else 0.0,
                    n_points, service,
                ))
                start = end = timestamp
                columns = set(events[timestamp])
                point_scores = [score_at(timestamp, columns)]
                n_points = 1

        incidents.append(_build_incident(
            start, end, columns,
            float(np.mean(point_scores)) if point_scores else 0.0,
            n_points, service,
        ))

    return sorted(
        incidents,
        key=lambda item: (-item.severity, -len(item.affected_columns),
                          -(item.t_end - item.t_start), item.t_start,
                          item.affected_services[0]),
    )


def evaluate_against_ground_truth(incidents, inject_time, tolerance_seconds=120):
    """Diagnostic-only matching; never use this to choose a test-time incident."""
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds cannot be negative")
    if not incidents:
        return {"detected": False, "delay_seconds": None, "n_incidents": 0}
    best = min(incidents, key=lambda item: (
        0 if item.t_start <= inject_time <= item.t_end
        else min(abs(item.t_start-inject_time), abs(item.t_end-inject_time))
    ))
    delay = best.t_start - inject_time
    detected = (
        best.t_start <= inject_time <= best.t_end
        or abs(delay) <= tolerance_seconds
        or abs(best.t_end - inject_time) <= tolerance_seconds
    )
    return {"detected": detected, "delay_seconds": delay,
            "n_incidents": len(incidents), "matched_incident": best}
