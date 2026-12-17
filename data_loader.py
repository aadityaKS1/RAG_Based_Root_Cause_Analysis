
"""
Loader for RCAEval-style dataset folders (RE1 / RE2 / RE3).

Expected layout:

    <dataset_root>/<service>_<fault>/<case_id>/data.csv
    <dataset_root>/<service>_<fault>/<case_id>/inject_time.txt
    <dataset_root>/<service>_<fault>/<case_id>/logs.csv
    <dataset_root>/<service>_<fault>/<case_id>/traces.csv

RE1 = metrics only.
RE2/RE3 = metrics + logs + traces.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Case:
    """Represents one failure case in the RCAEval dataset."""

    dataset_root: str
    service_fault_dir: str
    case_id: str
    root_cause_service: str
    fault_type: str
    case_dir: str

    inject_time: Optional[int] = None

    metrics_path: Optional[str] = None
    logs_path: Optional[str] = None
    traces_path: Optional[str] = None

    
    def load_metrics(self) -> pd.DataFrame:
        if not self.metrics_path:
            raise FileNotFoundError(f"No data.csv found in {self.case_dir}")

        df = pd.read_csv(self.metrics_path)

        if "time" not in df.columns:
            raise ValueError(f"Missing time column in {self.metrics_path}")

        primary = pd.to_numeric(df["time"], errors="coerce")

        # Use time.1 only when overlapping timestamps agree.
        if "time.1" in df.columns:
            secondary = pd.to_numeric(df["time.1"], errors="coerce")
            overlap = primary.notna() & secondary.notna()

            conflicts = (primary[overlap] != secondary[overlap]).any()

            if not conflicts:
                primary = primary.fillna(secondary)

        # Keep only rows with valid primary timestamps.
        valid_time = primary.notna() & ~primary.isin([float("inf"), float("-inf")])

        dropped_rows = int((~valid_time).sum())

        df = df.loc[valid_time].copy()
        df["time"] = primary.loc[valid_time]

        if df.empty:
            raise ValueError(f"No valid timestamp rows in {self.metrics_path}")

        # Remove duplicate timestamp helper column.
        if "time.1" in df.columns:
            df = df.drop(columns=["time.1"])

        # Clean metric values.
        metric_cols = [c for c in df.columns if c != "time"]

        for col in metric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df[metric_cols] = (
            df[metric_cols]
            .replace([np.inf, -np.inf], np.nan)
            .ffill()
            .fillna(0)
        )

        # RCAEval convention.
        df = df.loc[:, ~df.columns.str.endswith("_latency-50")]

        df = df.rename(columns={
            c: c.replace("_latency-90", "_latency")
            for c in df.columns
            if c.endswith("_latency-90")
        })

        if dropped_rows:
            print(
                f"[DATA CLEANING] {self.service_fault_dir}/{self.case_id}: "
                f"dropped {dropped_rows} rows with invalid timestamps"
            )

        return df


    def load_logs(self) -> Optional[pd.DataFrame]:
        """Load logs if available."""

        if not self.logs_path:
            return None

        return pd.read_csv(self.logs_path)

    def load_traces(self) -> Optional[pd.DataFrame]:
        """Load traces if available."""

        if not self.traces_path:
            return None

        return pd.read_csv(self.traces_path)


def _parse_service_fault(dirname: str) -> tuple[str, str]:
    """
    Parse service and fault type from folder names.

    Examples:
        frontend_cpu       -> frontend, cpu
        cartservice_mem    -> cartservice, mem
        ts-order-service_mem -> ts-order-service, mem
    """

    known_faults = {
        "cpu",
        "mem",
        "disk",
        "delay",
        "loss",
        "socket",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
    }

    parts = dirname.split("_")

    if len(parts) >= 2 and parts[-1] in known_faults:
        fault = parts[-1]
        service = "_".join(parts[:-1])

        return service, fault

    # Fallback: split using the last underscore.
    service, _, fault = dirname.rpartition("_")

    return (
        service or dirname,
        fault or "unknown"
    )


def discover_cases(dataset_root: str) -> list[Case]:
    """
    Discover all cases containing data.csv under a dataset root.

    Example:
        discover_cases("data/RE1/RE1-OB")
    """

    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_root}"
        )

    cases: list[Case] = []

    pattern = os.path.join(
        dataset_root,
        "**",
        "data.csv"
    )

    for data_path in sorted(
        glob.glob(pattern, recursive=True)
    ):

        case_dir = os.path.dirname(data_path)

        service_fault_dir = os.path.basename(
            os.path.dirname(case_dir)
        )

        case_id = os.path.basename(case_dir)

        service, fault = _parse_service_fault(
            service_fault_dir
        )

        # Read injection timestamp if available.
        inject_time = None

        inject_path = os.path.join(
            case_dir,
            "inject_time.txt"
        )

        if os.path.exists(inject_path):
            with open(
                inject_path,
                "r",
                encoding="utf-8"
            ) as file:

                lines = file.readlines()

                if lines and lines[0].strip():
                    inject_time = int(
                        lines[0].strip()
                    )

        # Optional logs and traces.
        logs_path = os.path.join(
            case_dir,
            "logs.csv"
        )

        traces_path = os.path.join(
            case_dir,
            "traces.csv"
        )

        cases.append(
            Case(
                dataset_root=dataset_root,
                service_fault_dir=service_fault_dir,
                case_id=case_id,
                root_cause_service=service,
                fault_type=fault,
                case_dir=case_dir,
                inject_time=inject_time,
                metrics_path=data_path,
                logs_path=(
                    logs_path
                    if os.path.exists(logs_path)
                    else None
                ),
                traces_path=(
                    traces_path
                    if os.path.exists(traces_path)
                    else None
                ),
            )
        )

    return cases


if __name__ == "__main__":

    import sys

    root = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/RE1/RE1-OB"
    )

    print(
        f"Dataset root: {root}"
    )

    cases = discover_cases(root)

    print(
        f"Found {len(cases)} cases."
    )

    for case in cases[:5]:

        print(
            f"Service={case.root_cause_service:20s} "
            f"Fault={case.fault_type:8s} "
            f"Case={case.case_id:4s} "
            f"Injection={case.inject_time} "
            f"Logs={'yes' if case.logs_path else 'no'} "
            f"Traces={'yes' if case.traces_path else 'no'}"
        )
