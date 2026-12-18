
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import re

FAULTS = {
    "cpu", "mem", "memory", "disk", "delay", "loss", "socket",
    "f1", "f2", "f3", "f4", "f5"
}


@dataclass
class Case:
    dataset: str
    subset: str
    case_id: str
    service: str
    fault: str
    folder: Path
    metrics_path: Path
    inject_time: float | None
    logs_path: Path | None = None
    traces_path: Path | None = None

    def metrics(self) -> pd.DataFrame:
        df = pd.read_csv(self.metrics_path, low_memory=False)

        if "time" not in df.columns:
            raise ValueError(
                f"{self.metrics_path}: missing 'time' column"
            )

        df["time"] = pd.to_numeric(df["time"], errors="coerce")

        df = (
            df.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=["time"])
            .sort_values("time")
            .drop_duplicates("time", keep="last")
        )

        for col in df.columns:
            if col != "time":
                df[col] = pd.to_numeric(df[col], errors="coerce")

        metric_cols = [c for c in df.columns if c != "time"]

        if metric_cols:
            df[metric_cols] = (
                df[metric_cols]
                .ffill()
                .bfill()
                .fillna(0)
            )

        # Preserve the established RCAEval percentile convention.
        df = df.loc[
            :, ~df.columns.str.endswith("_latency-50")
        ]

        df = df.rename(
            columns={
                c: c.replace("_latency-90", "_latency")
                for c in df.columns
                if c.endswith("_latency-90")
            }
        )

        if len(df) < 3:
            raise ValueError(
                f"{self.metrics_path}: fewer than 3 valid metric rows"
            )

        return df.reset_index(drop=True)

    def logs(self):
        if self.logs_path is None:
            return None

        return pd.read_csv(self.logs_path, low_memory=False)

    def traces(self):
        if self.traces_path is None:
            return None

        return pd.read_csv(self.traces_path, low_memory=False)



def _parse_label(folder_name: str):
    """
    Parse service and fault labels, including fault variants
    such as ts-route-service_f3_1.
    """
    match = re.match(
        r"^(.*)_(cpu|mem|memory|disk|delay|loss|socket|f[1-5](?:_\d+)?)$",
        folder_name,
        flags=re.IGNORECASE
    )

    if match:
        service = match.group(1)
        fault = match.group(2).lower()
        return service, fault

    return folder_name, "unknown"



def discover_cases(dataset_root: str | Path) -> list[Case]:
    """
    Discover numbered benchmark cases.

    Expected structure:
        RE2-OB/
            checkoutservice_cpu/
                1/
                    metrics.csv
                2/
                    metrics.csv
                3/
                    metrics.csv
                multi-source-data/
                    metrics.csv

    Only numeric case directories are included.
    Supplementary directories such as multi-source-data are ignored.
    Their original files are not modified or deleted.
    """

    root = Path(dataset_root)

    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder does not exist: {root}"
        )

    dataset_name = root.parent.name.upper()

    if dataset_name in {"RE1", "RE2", "RE3"}:
        dataset = dataset_name
    else:
        dataset = root.name.upper()

    subset = root.name.upper()

    found = {}

    for metric_name in ("data.csv", "metrics.csv"):

        for metric_file in root.rglob(metric_name):

            if not metric_file.is_file():
                continue

            folder = metric_file.parent

            # Benchmark experiment IDs are numeric.
            # Ignore multi-source-data and other auxiliary folders.
            case_id = folder.name

            if not case_id.isdigit():
                continue

            label_folder = folder.parent.name
            service, fault = _parse_label(label_folder)

            # Read injection timestamp if available.
            inject_file = folder / "inject_time.txt"
            inject = None

            if inject_file.exists():
                raw = (
                    inject_file
                    .read_text(
                        encoding="utf-8",
                        errors="replace"
                    )
                    .strip()
                    .splitlines()
                )

                if raw:
                    try:
                        inject = float(raw[0].strip())
                    except (ValueError, TypeError):
                        inject = None

            logs = folder / "logs.csv"
            traces = folder / "traces.csv"

            case = Case(
                dataset=dataset,
                subset=subset,
                case_id=case_id,
                service=service,
                fault=fault,
                folder=folder,
                metrics_path=metric_file,
                inject_time=inject,
                logs_path=logs if logs.is_file() else None,
                traces_path=traces if traces.is_file() else None,
            )

            # Prevent duplicate discovery if a folder contains
            # both supported metric filenames.
            found[str(folder.resolve())] = case

    return sorted(
        found.values(),
        key=lambda c: (
            c.service,
            c.fault,
            int(c.case_id),
        )
    )
