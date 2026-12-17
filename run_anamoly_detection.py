"""Diagnostic evaluation of anomaly detection against injection timestamps."""
from __future__ import annotations
import argparse
import pandas as pd
from data_loader import discover_cases
from data_split import dataset_tag
from anamoly_detection import (DEFAULT_WINDOW, DEFAULT_THETA, DEFAULT_MIN_COLUMNS,
    DEFAULT_GAP_SECONDS, detect_anomalous_points, form_incidents,
    evaluate_against_ground_truth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--theta", type=float, default=DEFAULT_THETA)
    parser.add_argument("--min-columns", type=int, default=DEFAULT_MIN_COLUMNS)
    parser.add_argument("--gap-seconds", type=int, default=DEFAULT_GAP_SECONDS)
    parser.add_argument("--tolerance-seconds", type=int, default=120)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cases = discover_cases(args.dataset_root)
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit(f"No cases found under {args.dataset_root}")
    rows = []
    for case in cases:
        if case.inject_time is None:
            continue
        try:
            df = case.load_metrics()
            anomalies = detect_anomalous_points(df, window=args.window, theta=args.theta,
                                                 min_columns=args.min_columns)
            incidents = form_incidents(anomalies, gap_seconds=args.gap_seconds)
            result = evaluate_against_ground_truth(incidents, case.inject_time,
                                                    args.tolerance_seconds)
            normal = anomalies.loc[anomalies["time"] < case.inject_time, "is_anomaly"]
            rows.append({"case": f"{case.service_fault_dir}/{case.case_id}",
                         "detected": result["detected"],
                         "delay_seconds": result["delay_seconds"],
                         "n_incidents": result["n_incidents"],
                         "normal_fp_rate": float(normal.mean()) if len(normal) else 0.0})
        except Exception as exc:
            print(f"[skip] {case.service_fault_dir}/{case.case_id}: {exc}")
    report = pd.DataFrame(rows)
    if report.empty:
        raise SystemExit("No cases with usable injection timestamps were evaluated.")
    print(report.to_string(index=False))
    print(f"Detection rate: {report.detected.mean():.1%} ({report.detected.sum()}/{len(report)})")
    print(f"Mean normal-period false-positive rate: {report.normal_fp_rate.mean():.1%}")
    out = f"anomaly_detection_report_{dataset_tag(args.dataset_root)}.csv"
    report.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
