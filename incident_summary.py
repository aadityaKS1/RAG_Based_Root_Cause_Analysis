"""
Incident Summary Builder -- the "Telemetry Retrieval" block of Section 3.2.

RE2/RE3 note: logs.csv / traces.csv follow the RCAEval schema documented in
the benchmark paper -- logs: (timestamp, service, message); traces:
(timestamp, trace_id, span_id, service, operation, duration, response_code).
Real exports sometimes rename these (e.g. "time" instead of "timestamp",
"service_name" instead of "service"), so column lookup below is tolerant of
a few common variants. If your files use different headers than the ones
below, tell me the actual header row and I'll adjust the candidate lists.

Turns an Incident (from anamoly_detection.form_incidents) into a compact,
structured TEXT summary of what happened, using the case's own telemetry.

That summary has two jobs downstream:
  1. It is the QUERY the retrieval layer searches with.
  2. It is the FIRST block of evidence handed to the LLM.

The SAME builder is used two ways: on the current/test incident (-> retrieval
query) and on each history incident (-> knowledge-base entry). So it is
label-free -- it only describes telemetry. The root-cause label is attached
later, during KB prep.

RANKING: metrics are ranked by significance = |peak - baseline| / wiggle,
where 'wiggle' is the baseline standard deviation BUT floored at a few percent
of the baseline value. The floor matters: without it, smooth slow-drifting
metrics (e.g. memory in bytes) get a near-zero std, so even a trivial 1% move
looks like a huge z-score and drowns out the real signal. The floor makes a
metric prove it moved by a meaningful fraction of itself, so genuine spikes
(a CPU pinned at 100%, a latency 10x) rank above byte-scale noise.

Currently metrics-only (RE1). Logs/traces (RE2, RE3) are marked TODO.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from anamoly_detection import Incident


@dataclass
class MetricChange:
    column: str
    baseline: float
    peak_value: float
    peak_time: int
    direction: str          # "rose" or "fell"
    ratio: float | None     # peak / baseline, or None if baseline ~ 0
    significance: float     # |peak - baseline| / floored-wiggle

    def as_line(self) -> str:
        base = f"{self.baseline:.4g}"
        peak = f"{self.peak_value:.4g}"
        if self.ratio is not None and np.isfinite(self.ratio):
            mag = f"{self.ratio:.1f}x"
        else:
            mag = f"0 -> {self.peak_value:.4g}"  # baseline was ~0
        return (f"  {self.column:<26} baseline~={base:<11} -> "
                f"{self.direction} to {peak} at t={self.peak_time} ({mag})")


def _summarise_metric(
    column: str,
    times: np.ndarray,
    values: np.ndarray,
    incident_start: int,
    incident_end: int,
    noise_floor_frac: float,
) -> MetricChange | None:
    during_mask = (times >= incident_start) & (times <= incident_end)
    if not during_mask.any():
        return None

    baseline_mask = times < incident_start
    if baseline_mask.sum() >= 3:
        baseline = float(np.median(values[baseline_mask]))
        baseline_std = float(np.std(values[baseline_mask]))
    else:
        baseline = float(np.median(values))
        baseline_std = float(np.std(values))

    during_vals = values[during_mask]
    during_times = times[during_mask]
    deviations = during_vals - baseline
    peak_idx = int(np.argmax(np.abs(deviations)))
    peak_value = float(during_vals[peak_idx])
    peak_time = int(during_times[peak_idx])
    deviation = abs(peak_value - baseline)
    if deviation == 0:
        return None

    direction = "rose" if peak_value > baseline else "fell"
    ratio = (peak_value / baseline) if abs(baseline) > 1e-9 else None

    # significance with a NOISE FLOOR: the wiggle can't be smaller than
    # noise_floor_frac of the baseline. Stops smooth big-scale metrics from
    # faking a huge z on a trivial percentage move.
    wiggle = max(baseline_std, noise_floor_frac * abs(baseline), 1e-9)
    significance = min(deviation / wiggle, 50.0)  # cap: avoids blow-up when baseline~=0

    return MetricChange(column, baseline, peak_value, peak_time,
                        direction, ratio, significance)


# ---------------------------------------------------------------------------
# Logs / Traces (RE2, RE3) -- was TODO, now implemented.
# ---------------------------------------------------------------------------

_LOG_TIME_COLS = ("timestamp", "time", "Timestamp", "Time")
_LOG_SERVICE_COLS = ("service", "service_name", "ServiceName", "pod", "container")
_LOG_MESSAGE_COLS = ("message", "log", "msg", "content", "Message")

_TRACE_TIME_COLS = _LOG_TIME_COLS
_TRACE_SERVICE_COLS = _LOG_SERVICE_COLS
_TRACE_OP_COLS = ("operation", "operation_name", "span_name", "OperationName")
_TRACE_DURATION_COLS = ("duration", "duration_ms", "latency", "duration_us")
_TRACE_STATUS_COLS = ("response_code", "status_code", "http_status", "status")

_ERROR_KEYWORDS = ("error", "exception", "fail", "timeout", "traceback",
                    "oom", "killed", "refused", "panic", "fatal")


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def summarize_logs(
    logs_df: pd.DataFrame | None,
    incident_start: int,
    incident_end: int,
    top_n: int = 3,
) -> str | None:
    """
    Eq-adjacent (Section 3.2, logs): which services logged the most
    error-looking lines during the incident window, plus one example
    message per top service. Returns None if logs_df is missing/unusable
    so the caller can omit the section entirely.
    """
    if logs_df is None or logs_df.empty:
        return None

    time_col = _find_col(logs_df, _LOG_TIME_COLS)
    svc_col = _find_col(logs_df, _LOG_SERVICE_COLS)
    msg_col = _find_col(logs_df, _LOG_MESSAGE_COLS)
    if time_col is None or msg_col is None:
        return None

    window = logs_df[(logs_df[time_col] >= incident_start) &
                      (logs_df[time_col] <= incident_end)]
    if window.empty:
        return None

    is_error = window[msg_col].astype(str).str.lower().str.contains(
        "|".join(_ERROR_KEYWORDS), regex=True, na=False)
    err_window = window[is_error]
    if err_window.empty:
        return None

    if svc_col:
        counts = err_window[svc_col].value_counts().head(top_n)
        lines = [f"Log anomalies: {len(err_window)} error-like lines in the "
                 f"incident window across {err_window[svc_col].nunique()} service(s)."]
        for svc, n in counts.items():
            example = str(err_window[err_window[svc_col] == svc][msg_col].iloc[0])[:140]
            lines.append(f"  {svc:<20} {n} error line(s); e.g. \"{example}\"")
    else:
        example = str(err_window[msg_col].iloc[0])[:140]
        lines = [f"Log anomalies: {len(err_window)} error-like lines in the "
                 f"incident window; e.g. \"{example}\""]
    return "\n".join(lines)


def summarize_traces(
    traces_df: pd.DataFrame | None,
    incident_start: int,
    incident_end: int,
    top_n: int = 3,
) -> str | None:
    """
    Which (service, operation) pairs got slower or started erroring during
    the incident window, vs. their own pre-incident baseline. Returns None
    if traces_df is missing/unusable.
    """
    if traces_df is None or traces_df.empty:
        return None

    time_col = _find_col(traces_df, _TRACE_TIME_COLS)
    svc_col = _find_col(traces_df, _TRACE_SERVICE_COLS)
    op_col = _find_col(traces_df, _TRACE_OP_COLS)
    dur_col = _find_col(traces_df, _TRACE_DURATION_COLS)
    status_col = _find_col(traces_df, _TRACE_STATUS_COLS)
    if time_col is None or svc_col is None or dur_col is None:
        return None

    window = traces_df[(traces_df[time_col] >= incident_start) &
                        (traces_df[time_col] <= incident_end)]
    baseline = traces_df[traces_df[time_col] < incident_start]
    if window.empty:
        return None

    group_cols = [svc_col] + ([op_col] if op_col else [])
    win_stats = window.groupby(group_cols)[dur_col].agg(["mean", "count"])
    base_stats = baseline.groupby(group_cols)[dur_col].mean() if not baseline.empty else None

    rows = []
    for key, row in win_stats.iterrows():
        base_mean = base_stats.get(key) if base_stats is not None else None
        slowdown = (row["mean"] / base_mean) if base_mean and base_mean > 0 else None
        rows.append((key, row["mean"], row["count"], slowdown))

    # rank by slowdown ratio when we have a baseline, else by raw mean duration
    rows.sort(key=lambda r: (r[3] if r[3] is not None else 0, r[1]), reverse=True)
    top = rows[:top_n]
    if not top:
        return None

    lines = ["Trace anomalies (span duration, incident window vs baseline):"]
    for key, mean_dur, count, slowdown in top:
        label = key if isinstance(key, str) else "/".join(str(k) for k in key)
        if slowdown is not None:
            lines.append(f"  {label:<30} mean={mean_dur:.4g} ({slowdown:.1f}x baseline, n={count})")
        else:
            lines.append(f"  {label:<30} mean={mean_dur:.4g} (no baseline, n={count})")

    if status_col and status_col in window.columns:
        errs = window[window[status_col].astype(str).str.match(r"^[45]\d\d$", na=False)]
        if not errs.empty:
            err_counts = errs.groupby(svc_col).size().sort_values(ascending=False).head(top_n)
            lines.append("Error-status spans by service: " +
                         ", ".join(f"{s}={n}" for s, n in err_counts.items()))
    return "\n".join(lines)


def build_incident_summary(
    incident: Incident,
    df: pd.DataFrame,
    time_col: str = "time",
    buffer_seconds: int = 60,
    max_metrics: int = 12,
    min_significance: float = 3.0,
    min_shown: int = 5,
    noise_floor_frac: float = 0.05,
    logs_df: pd.DataFrame | None = None,
    traces_df: pd.DataFrame | None = None,
) -> str:
    """
    Build the structured text summary for one incident.

    Args:
        incident: the Incident to describe.
        df: the SAME case's telemetry the incident was detected in.
        buffer_seconds: buffer b for the retrieval window (Eq. 3-5).
        max_metrics: cap on metrics listed, most significant first.
        min_significance: hide metrics below this significance (drops noise).
        min_shown: always show at least this many, even if the filter is strict.
        noise_floor_frac: a metric's wiggle is floored at this fraction of its
            baseline (0.05 = 5%). Higher -> stricter about relative movement.
        logs_df: optional, this case's full logs.csv (RE2/RE3). None -> no
            log section (RE1 behavior unchanged).
        traces_df: optional, this case's full traces.csv (RE2/RE3). None ->
            no trace section (RE1 behavior unchanged).
    """
    start, end = incident.retrieval_window(buffer_seconds)
    window_df = df[(df[time_col] >= start) & (df[time_col] <= end)].sort_values(time_col)
    times = window_df[time_col].to_numpy()

    candidate_cols = list(incident.affected_columns) or \
                     [c for c in df.columns if c != time_col]

    changes: list[MetricChange] = []
    for col in candidate_cols:
        if col not in window_df.columns:
            continue
        values = window_df[col].to_numpy(dtype=float)
        change = _summarise_metric(col, times, values,
                                   incident.t_start, incident.t_end, noise_floor_frac)
        if change is not None:
            changes.append(change)

    changes.sort(key=lambda c: (c.significance,
                                abs(c.ratio - 1) if (c.ratio and np.isfinite(c.ratio)) else 0.0),
                 reverse=True)
    significant = [c for c in changes if c.significance >= min_significance]
    if len(significant) < min_shown:
        significant = changes[:min_shown]
    shown = significant[:max_metrics]
    hidden = len(changes) - len(shown)

    # ---- format for RETRIEVAL: lead with the discriminative signal, and
    # drop the boilerplate (headers, timestamps, all-13-services list) that
    # made every summary look ~98% identical to the embedder. ----
    if not shown:
        return "No significant anomaly detected in the incident window."

    def _mag(c: MetricChange) -> str:
        if c.ratio is not None and np.isfinite(c.ratio):
            return f"{c.ratio:.1f}x"
        return f"0 to {c.peak_value:.3g}"

    def _svc(col: str) -> str:
        for suf in ("_cpu", "_mem", "_load", "_latency", "_error",
                    "_workload", "_disk"):
            if col.endswith(suf):
                return col[:-len(suf)]
        return col.rsplit("_", 1)[0]

    top = shown[0]
    lines = [
        f"Primary anomaly: {top.column} {top.direction} {_mag(top)} "
        f"(baseline {top.baseline:.3g} to peak {top.peak_value:.3g})."
    ]
    if len(shown) > 1:
        others = "; ".join(f"{c.column} {c.direction} {_mag(c)}" for c in shown[1:6])
        lines.append(f"Other anomalies: {others}.")

    # top services BY SIGNIFICANCE (not all affected services) -- this line
    # now actually differs between incidents, so it helps discrimination.
    top_services: list[str] = []
    for c in shown:
        s = _svc(c.column)
        if s not in top_services:
            top_services.append(s)
    lines.append(f"Services involved: {', '.join(top_services[:5])}.")

    log_section = summarize_logs(logs_df, incident.t_start, incident.t_end)
    if log_section:
        lines.append(log_section)

    trace_section = summarize_traces(traces_df, incident.t_start, incident.t_end)
    if trace_section:
        lines.append(trace_section)

    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        from data_loader import discover_cases
        from anamoly_detection import detect_anomalous_points, form_incidents
        cases = discover_cases(sys.argv[1])
        if not cases:
            print(f"No cases under {sys.argv[1]}"); sys.exit(1)
        case = cases[0]
        df = case.load_metrics()
        logs_df = case.load_logs()
        traces_df = case.load_traces()
        incidents = form_incidents(detect_anomalous_points(df))
        print(f"Case {case.service_fault_dir}/{case.case_id}: {len(incidents)} incident(s) "
              f"(logs={'yes' if logs_df is not None else 'no'}, "
              f"traces={'yes' if traces_df is not None else 'no'})\n")
        for inc in incidents:
            print(build_incident_summary(inc, df, logs_df=logs_df, traces_df=traces_df)); print()
    else:
        print("Run:  python incident_summary.py <dataset_root>")