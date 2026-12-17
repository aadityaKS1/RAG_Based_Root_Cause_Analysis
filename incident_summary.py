"""Build concise, service-aware, label-free summaries from incident telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from anamoly_detection import Incident, metric_family, service_from_metric


@dataclass
class MetricChange:
    column: str
    baseline: float
    peak_value: float
    peak_time: int
    direction: str
    ratio: float | None
    significance: float


def _numeric_frame(df: pd.DataFrame, time_col: str):
    if time_col not in df.columns:
        raise ValueError(f"Missing time column {time_col!r}")
    out = df.copy()
    out[time_col] = pd.to_numeric(out[time_col], errors="coerce")
    if out[time_col].isna().any():
        raise ValueError("Time column contains invalid values.")
    for col in out.columns:
        if col != time_col:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan)


def _summarise_metric(column, times, values, incident_start, incident_end,
                      noise_floor_frac):
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    valid = np.isfinite(times) & np.isfinite(values)
    times, values = times[valid], values[valid]
    during = (times >= incident_start) & (times <= incident_end)
    if not during.any():
        return None
    baseline_values = values[times < incident_start]
    if len(baseline_values) < 3:
        return None
    baseline = float(np.median(baseline_values))
    baseline_std = float(np.std(baseline_values))
    dv, dt = values[during], times[during]
    idx = int(np.argmax(np.abs(dv - baseline)))
    peak, peak_time = float(dv[idx]), int(dt[idx])
    deviation = abs(peak - baseline)
    if deviation <= 0:
        return None
    direction = "rose" if peak > baseline else "fell"
    ratio = peak / baseline if abs(baseline) > 1e-9 else None
    wiggle = max(baseline_std, noise_floor_frac * abs(baseline), 1e-9)
    significance = min(deviation / wiggle, 50.0)
    return MetricChange(column, baseline, peak, peak_time, direction, ratio, significance)


_LOG_TIME = ("timestamp", "time", "Timestamp", "Time")
_LOG_SERVICE = ("service", "service_name", "ServiceName", "pod", "container")
_LOG_MESSAGE = ("message", "log", "msg", "content", "Message")
_TRACE_OP = ("operation", "operation_name", "span_name", "OperationName")
_TRACE_DURATION = ("duration", "duration_ms", "latency", "duration_us")
_TRACE_STATUS = ("response_code", "status_code", "http_status", "status")
_ERRORS = ("error", "exception", "fail", "timeout", "traceback", "oom",
           "killed", "refused", "panic", "fatal")


def _find_col(df, candidates):
    return next((c for c in candidates if c in df.columns), None)


def summarize_logs(logs_df, incident_start, incident_end, top_n=3):
    if logs_df is None or logs_df.empty:
        return None
    time_col, svc_col = _find_col(logs_df, _LOG_TIME), _find_col(logs_df, _LOG_SERVICE)
    msg_col = _find_col(logs_df, _LOG_MESSAGE)
    if time_col is None or msg_col is None:
        return None
    frame = logs_df.copy()
    frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce")
    frame = frame[frame[time_col].between(incident_start, incident_end)]
    if frame.empty:
        return None
    mask = frame[msg_col].astype(str).str.lower().str.contains("|".join(_ERRORS), regex=True, na=False)
    errors = frame[mask]
    if errors.empty:
        return None
    lines = [f"Log anomalies: {len(errors)} error-like lines in incident window."]
    if svc_col:
        for svc, count in errors[svc_col].value_counts().head(top_n).items():
            msg = str(errors.loc[errors[svc_col] == svc, msg_col].iloc[0])[:140]
            lines.append(f"  {svc}: {count} error-like lines; example: {msg}")
    else:
        lines.append(f"  Example: {str(errors[msg_col].iloc[0])[:140]}")
    return "\n".join(lines)


def summarize_traces(traces_df, incident_start, incident_end, top_n=3):
    if traces_df is None or traces_df.empty:
        return None
    time_col = _find_col(traces_df, _LOG_TIME)
    svc_col = _find_col(traces_df, _LOG_SERVICE)
    op_col = _find_col(traces_df, _TRACE_OP)
    dur_col = _find_col(traces_df, _TRACE_DURATION)
    status_col = _find_col(traces_df, _TRACE_STATUS)
    if time_col is None or svc_col is None or dur_col is None:
        return None
    frame = traces_df.copy()
    frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce")
    frame[dur_col] = pd.to_numeric(frame[dur_col], errors="coerce")
    frame = frame.dropna(subset=[time_col, dur_col])
    window = frame[frame[time_col].between(incident_start, incident_end)]
    baseline = frame[frame[time_col] < incident_start]
    if window.empty:
        return None
    group_cols = [svc_col] + ([op_col] if op_col else [])
    current = window.groupby(group_cols)[dur_col].agg(["mean", "count"])
    previous = baseline.groupby(group_cols)[dur_col].mean() if not baseline.empty else None
    rows = []
    for key, row in current.iterrows():
        base = previous.get(key) if previous is not None else None
        ratio = row["mean"] / base if base is not None and pd.notna(base) and base > 0 else None
        rows.append((key, float(row["mean"]), int(row["count"]), ratio))
    rows.sort(key=lambda item: (item[3] if item[3] is not None else -1, item[1]), reverse=True)
    lines = ["Trace span duration during incident:"]
    for key, mean, count, ratio in rows[:top_n]:
        label = key if isinstance(key, str) else "/".join(map(str, key))
        suffix = f"{ratio:.1f}x baseline" if ratio is not None else "baseline unavailable"
        lines.append(f"  {label}: mean={mean:.4g}, {suffix}, n={count}")
    if status_col:
        errors = window[window[status_col].astype(str).str.match(r"^[45][0-9]{2}$", na=False)]
        if not errors.empty:
            counts = errors.groupby(svc_col).size().sort_values(ascending=False).head(top_n)
            lines.append("Error-status spans: " + ", ".join(f"{s}={n}" for s, n in counts.items()))
    return "\n".join(lines)


def build_incident_summary(incident: Incident, df: pd.DataFrame, time_col="time",
                           buffer_seconds=60, max_metrics=12, min_significance=3.0,
                           min_shown=3, noise_floor_frac=0.05, logs_df=None,
                           traces_df=None) -> str:
    if buffer_seconds < 0 or max_metrics < 1 or min_shown < 0 or noise_floor_frac < 0:
        raise ValueError("Invalid summary parameters.")
    frame = _numeric_frame(df, time_col)
    start, end = incident.retrieval_window(buffer_seconds)
    window = frame[frame[time_col].between(start, end)].sort_values(time_col)
    times = window[time_col].to_numpy(dtype=float)
    candidates = [c for c in incident.affected_columns if c in window.columns]
    changes = []
    for col in candidates:
        change = _summarise_metric(
            col, times, window[col].to_numpy(dtype=float),
            incident.t_start, incident.t_end, noise_floor_frac
        )
        if change is not None:
            changes.append(change)
    changes.sort(key=lambda c: (-c.significance, c.column))
    selected = [c for c in changes if c.significance >= min_significance]
    if len(selected) < min_shown:
        selected = changes[:min_shown]
    shown = selected[:max_metrics]
    if not shown:
        return (
            f"Incident candidate: service={', '.join(incident.affected_services)}; "
            f"window={incident.t_start}-{incident.t_end}; "
            "no metric had sufficient pre-incident baseline data."
        )

    top = shown[0]
    magnitude = (
        f"{top.ratio:.2f}x" if top.ratio is not None and np.isfinite(top.ratio)
        else f"{top.baseline:.4g} to {top.peak_value:.4g}"
    )
    lines = [
        f"Primary anomaly: {top.column} {top.direction} {magnitude} "
        f"(baseline {top.baseline:.4g}, peak {top.peak_value:.4g})."
    ]
    if len(shown) > 1:
        lines.append("Related metric changes: " + "; ".join(
            f"{c.column} {c.direction} (significance={c.significance:.2f})"
            for c in shown[1:]
        ) + ".")
    families = sorted({metric_family(c.column) for c in shown})
    lines.append(f"Service: {', '.join(incident.affected_services)}.")
    lines.append(f"Metric families: {', '.join(families)}.")
    lines.append(f"Incident window: {incident.t_start} to {incident.t_end}.")
    if incident.severity:
        lines.append(f"Detection severity score: {incident.severity:.2f}.")
    log_text = summarize_logs(logs_df, incident.t_start, incident.t_end)
    trace_text = summarize_traces(traces_df, incident.t_start, incident.t_end)
    if log_text:
        lines.append(log_text)
    if trace_text:
        lines.append(trace_text)
    return "\n".join(lines)


def rank_incidents(incidents: list[Incident]) -> list[Incident]:
    """Label-free ranking: severity, independent metric support, then duration."""
    return sorted(
        incidents,
        key=lambda inc: (
            bool(inc.affected_services and inc.affected_services[0].startswith("node:")),
            -inc.severity,
            -len({metric_family(c) for c in inc.affected_columns}),
            -len(inc.affected_columns),
            -(inc.t_end - inc.t_start),
            inc.t_start,
            inc.affected_services[0] if inc.affected_services else "",
        ),
    )


def build_case_summary(incidents: list[Incident], df: pd.DataFrame, *,
                       buffer_seconds=60, max_incidents=5,
                       logs_df=None, traces_df=None) -> str | None:
    """Summarize several strongest service-specific incidents, without labels."""
    if max_incidents < 1:
        raise ValueError("max_incidents must be positive")
    ranked = rank_incidents(incidents)[:max_incidents]
    if not ranked:
        return None
    summaries = []
    for index, incident in enumerate(ranked, 1):
        text = build_incident_summary(
            incident, df, buffer_seconds=buffer_seconds,
            logs_df=logs_df, traces_df=traces_df
        )
        summaries.append(f"INCIDENT CANDIDATE {index}\n{text}")
    return "\n\n".join(summaries)
