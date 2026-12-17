"""Loader for RCAEval-style dataset case folders."""
from __future__ import annotations
import glob
import os
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class Case:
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
            raise ValueError(f"Missing 'time' column in {self.metrics_path}")
        df["time"] = pd.to_numeric(df["time"], errors="coerce")
        if df["time"].isna().any():
            raise ValueError(f"Invalid timestamps in {self.metrics_path}")
        df = df.replace([np.inf, -np.inf], np.nan)
        metric_cols = [c for c in df.columns if c != "time"]
        df[metric_cols] = df[metric_cols].apply(pd.to_numeric, errors="coerce")
        df[metric_cols] = df[metric_cols].ffill().fillna(0)
        df = df.loc[:, ~df.columns.str.endswith("_latency-50")]
        df = df.rename(columns={c: c.replace("_latency-90", "_latency")
                                for c in df.columns if c.endswith("_latency-90")})
        return df

    def load_logs(self) -> Optional[pd.DataFrame]:
        return pd.read_csv(self.logs_path) if self.logs_path else None

    def load_traces(self) -> Optional[pd.DataFrame]:
        return pd.read_csv(self.traces_path) if self.traces_path else None


def _parse_service_fault(dirname: str) -> tuple[str, str]:
    known = {"cpu", "mem", "disk", "delay", "loss", "socket",
             "f1", "f2", "f3", "f4", "f5"}
    parts = dirname.split("_")
    if len(parts) >= 2 and parts[-1] in known:
        return "_".join(parts[:-1]), parts[-1]
    service, _, fault = dirname.rpartition("_")
    return service or dirname, fault or "unknown"


def _read_inject_time(path: str) -> Optional[int]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        values = [line.strip() for line in fh if line.strip()]
    if not values:
        raise ValueError(f"Empty injection-time file: {path}")
    try:
        return int(float(values[0]))
    except ValueError as exc:
        raise ValueError(f"Invalid injection timestamp in {path}: {values[0]!r}") from exc


def discover_cases(dataset_root: str) -> list[Case]:
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")
    cases = []
    for data_path in sorted(glob.glob(os.path.join(dataset_root, "**", "data.csv"), recursive=True)):
        case_dir = os.path.dirname(data_path)
        service_fault_dir = os.path.basename(os.path.dirname(case_dir))
        service, fault = _parse_service_fault(service_fault_dir)
        inject_time = _read_inject_time(os.path.join(case_dir, "inject_time.txt"))
        logs_path = os.path.join(case_dir, "logs.csv")
        traces_path = os.path.join(case_dir, "traces.csv")
        cases.append(Case(dataset_root, service_fault_dir, os.path.basename(case_dir),
                          service, fault, case_dir, inject_time, data_path,
                          logs_path if os.path.isfile(logs_path) else None,
                          traces_path if os.path.isfile(traces_path) else None))
    keys = [(c.service_fault_dir, c.case_id) for c in cases]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate case identifiers discovered.")
    return cases
