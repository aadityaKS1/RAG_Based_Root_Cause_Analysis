
from __future__ import annotations

import re
import numpy as np
import pandas as pd


def service_from_metric(column: str) -> str:
    value = column.split("_", 1)[0]
    value = re.sub(r"-container$", "", value, flags=re.I)
    return value or "unknown"


def _finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]



def _robust_score(values, baseline):
    """
    Compare baseline and incident distributions using a
    bounded, numerically stable deviation score.
    """
    b = _finite(baseline)
    v = _finite(values)

    if len(b) < 10 or len(v) < 2:
        return 0.0, 0.0, 0.0, "insufficient_data"

    base_median = float(np.median(b))
    incident_median = float(np.median(v))

    mad = float(np.median(np.abs(b - base_median)))
    std = float(np.std(b))

    scale = max(
        1.4826 * mad,
        0.25 * std,
        abs(base_median) * 0.01,
        1e-6,
    )

    median_shift = (
        abs(incident_median - base_median) / scale
    )

    baseline_q90 = float(
        np.quantile(np.abs(b - base_median), 0.90)
    )

    incident_q90 = float(
        np.quantile(np.abs(v - base_median), 0.90)
    )

    tail_shift = max(
        0.0,
        (incident_q90 - baseline_q90) / scale
    )

    score = min(
        max(median_shift, min(tail_shift, 20.0)),
        20.0,
    )

    peak = float(
        v[np.argmax(np.abs(v - base_median))]
    )

    return float(score), base_median, peak, "reliable"



def _metric_group(metric: str) -> str:
    name = metric.lower()

    if "cpu-usage-seconds-total" in name:
        return "cpu_derived"

    if (
        "cpu-system-seconds-total" in name
        or "cpu-user-seconds-total" in name
    ):
        return "cpu"

    if (
        "memory-usage-bytes" in name
        or "memory-working-set-bytes" in name
    ):
        return "memory"

    return metric


def _validate_cpu_metric(values):
    """
    Flag suspicious non-monotonic CPU counters.

    This detects unusual behaviour. It does not establish
    whether the cause is a reset or a collection problem.
    """
    v = _finite(values)

    if len(v) < 10:
        return False, "insufficient_data"

    delta = np.diff(v)

    negative_ratio = float(np.mean(delta < -1e-9))
    zero_ratio = float(np.mean(np.abs(v) < 1e-12))

    if negative_ratio > 0.01:
        return False, "non_monotonic_counter"

    if zero_ratio > 0.30:
        return False, "excessive_zero_values"

    return True, "reliable"


def extract_features(
    df: pd.DataFrame,
    inject_time: float | None,
    baseline_seconds=300,
    incident_seconds=180,
    min_baseline_points=10,
    top_metrics=20,
):
    if "time" not in df.columns:
        raise ValueError("Metrics require a time column")

    df = df.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")

    times = df["time"].to_numpy(dtype=float)

    if len(times) < 12:
        return {
            "features": [],
            "service_scores": [],
            "summary": "Insufficient telemetry samples.",
            "unreliable_features": [],
        }

    if inject_time is None:
        cut = max(1, int(len(df) * 0.6))

        baseline_mask = np.arange(len(df)) < cut
        incident_mask = ~baseline_mask

        window_start = float(times[cut])
        window_end = float(times[-1])

    else:
        baseline_mask = (
            (times < inject_time)
            & (times >= inject_time - baseline_seconds)
        )

        incident_mask = (
            (times >= inject_time)
            & (times <= inject_time + incident_seconds)
        )

        window_start = float(inject_time)
        window_end = float(inject_time + incident_seconds)

    if (
        baseline_mask.sum() < min_baseline_points
        or incident_mask.sum() < 2
    ):
        if inject_time is not None:
            baseline_mask = times < inject_time
            incident_mask = times >= inject_time

        if baseline_mask.sum() < 3 or incident_mask.sum() < 2:
            return {
                "features": [],
                "service_scores": [],
                "summary": "Insufficient pre/post telemetry.",
                "unreliable_features": [],
            }

    rows = []

    for col in df.columns:
        if col == "time":
            continue

        metric = str(col)
        service = service_from_metric(metric)
        group = _metric_group(metric)

        # CPU usage is derived from CPU system + user.
        # Avoid counting it as independent evidence.
        if group == "cpu_derived":
            continue

        values = pd.to_numeric(
            df[col], errors="coerce"
        ).to_numpy(dtype=float)

        baseline_values = values[baseline_mask]
        incident_values = values[incident_mask]

        reliability = "reliable"

        if group == "cpu":
            valid, reason = _validate_cpu_metric(values)

            if not valid:
                reliability = reason

        if reliability != "reliable":
            b = _finite(baseline_values)
            v = _finite(incident_values)

            rows.append({
                "metric": metric,
                "service": service,
                "group": group,
                "score": 0.0,
                "baseline": (
                    float(np.median(b)) if len(b) else 0.0
                ),
                "peak": (
                    float(np.max(v)) if len(v) else 0.0
                ),
                "change": "unreliable",
                "reliability": reliability,
            })
            continue

        score, base, peak, status = _robust_score(
            incident_values,
            baseline_values,
        )

        if status != "reliable" or score <= 0:
            continue

        rows.append({
            "metric": metric,
            "service": service,
            "group": group,
            "score": score,
            "baseline": base,
            "peak": peak,
            "change": (
                "increased" if peak > base else "decreased"
            ),
            "reliability": "reliable",
        })

    reliable_rows = [
        row for row in rows
        if row["reliability"] == "reliable"
    ]

    unreliable_rows = [
        row for row in rows
        if row["reliability"] != "reliable"
    ]

    # Group correlated metrics by service and evidence type.
    grouped_scores = {}

    for row in reliable_rows:
        key = (row["service"], row["group"])

        grouped_scores.setdefault(key, []).append(
            row["score"]
        )

    service_group_scores = {}

    for (service, group), scores in grouped_scores.items():
        service_group_scores.setdefault(service, []).append(
            float(np.median(scores))
        )

    service_scores = {}

    for service, scores in service_group_scores.items():
        strongest = sorted(scores, reverse=True)[:3]
        service_scores[service] = float(np.mean(strongest))

    services = sorted(
        service_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )

    reliable_rows.sort(
        key=lambda row: (-row["score"], row["metric"])
    )

    selected_rows = reliable_rows[:top_metrics]

    if not selected_rows:
        summary = "No reliable significant metric deviations were found."
    else:
        text = [
            f"Analysis window: {window_start:.0f} to {window_end:.0f}."
        ]

        for row in selected_rows[:12]:
            text.append(
                f"{row['service']} metric {row['metric']} "
                f"{row['change']} "
                f"(robust deviation score {row['score']:.2f})."
            )

        if services:
            text.append(
                "Service anomaly scores: "
                + ", ".join(
                    f"{service}={score:.2f}"
                    for service, score in services[:10]
                )
            )

        if unreliable_rows:
            text.append(
                f"Flagged {len(unreliable_rows)} unreliable metrics."
            )

        summary = "\n".join(text)

    return {
        "features": selected_rows,
        "service_scores": services,
        "summary": summary,
        "unreliable_features": unreliable_rows,
    }


def enrich_with_logs_traces(
    summary: str,
    logs: pd.DataFrame | None,
    traces: pd.DataFrame | None,
    start: float | None,
    end: float | None,
) -> str:

    parts = [summary]

    if logs is not None and not logs.empty:
        msg_col = next(
            (
                c for c in ("message", "log", "msg", "content")
                if c in logs
            ),
            None,
        )

        if msg_col:
            frame = logs.copy()

            tcol = next(
                (c for c in ("timestamp", "time") if c in frame),
                None,
            )

            if tcol and start is not None and end is not None:
                t = pd.to_numeric(frame[tcol], errors="coerce")
                finite = t.dropna()

                if not finite.empty:
                    med = float(finite.median())

                    divisor = (
                        1e9 if med > 1e17
                        else 1e6 if med > 1e14
                        else 1e3 if med > 1e11
                        else 1
                    )

                    frame = frame[
                        t.div(divisor).between(start, end)
                    ]

            messages = frame[msg_col].dropna().astype(str)

            errorish = messages[
                messages.str.contains(
                    r"error|exception|failed|timeout|refused|panic|fatal|oom",
                    case=False,
                    regex=True,
                )
            ]

            if not errorish.empty:
                parts.append(
                    "Log evidence: "
                    + " | ".join(
                        errorish.head(5).str.slice(0, 180)
                    )
                )

    if traces is not None and not traces.empty:
        svc = next(
            (
                c for c in (
                    "serviceName",
                    "service",
                    "service_name",
                    "container_name",
                    "pod_name",
                )
                if c in traces
            ),
            None,
        )

        dur = next(
            (
                c for c in (
                    "duration",
                    "duration_ms",
                    "latency",
                    "duration_us",
                )
                if c in traces
            ),
            None,
        )

        if svc and dur:
            d = pd.to_numeric(traces[dur], errors="coerce")

            grouped = (
                d.groupby(traces[svc])
                .median()
                .dropna()
                .sort_values(ascending=False)
                .head(5)
            )

            if not grouped.empty:
                parts.append(
                    "Trace median durations: "
                    + ", ".join(
                        f"{key}={value:.4g}"
                        for key, value in grouped.items()
                    )
                )

    return "\n".join(parts)
