"""Build the shared history-only knowledge base."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

from data_loader import Case
from anamoly_detection import detect_anomalous_points, form_incidents
from incident_summary import build_case_summary
from data_split import case_key


@dataclass
class KBEntry:
    entry_id: str
    summary: str
    root_cause_service: str
    fault_type: str
    t_start: int
    t_end: int


def _pick_representative(incidents):
    """Return the strongest label-free incident for backward compatibility."""
    if not incidents:
        raise ValueError("Cannot select an incident from an empty list.")
    return max(
        incidents,
        key=lambda inc: (
            inc.severity,
            len(inc.affected_columns),
            inc.t_end - inc.t_start,
            -inc.t_start,
        ),
    )


def build_knowledge_base(history_cases: list[Case], buffer_seconds: int = 60,
                         verbose: bool = True) -> list[KBEntry]:
    entries, skipped = [], 0
    for index, case in enumerate(history_cases, 1):
        try:
            df = case.load_metrics()
            incidents = form_incidents(detect_anomalous_points(df))
            summary = build_case_summary(
                incidents, df, buffer_seconds=buffer_seconds, max_incidents=5,
                logs_df=case.load_logs(), traces_df=case.load_traces(),
            )
            if not summary:
                skipped += 1
                continue
            starts = [inc.t_start for inc in incidents]
            ends = [inc.t_end for inc in incidents]
            entries.append(KBEntry(
                case_key(case), summary, case.root_cause_service, case.fault_type,
                min(starts), max(ends),
            ))
        except Exception as exc:
            skipped += 1
            if verbose:
                print(f"[skip] {case_key(case)}: {exc}")
        if verbose and index % 25 == 0:
            print(f"Processed {index}/{len(history_cases)}; entries={len(entries)}")
    if verbose:
        print(f"Knowledge base: {len(entries)} entries; {skipped} skipped.")
    return entries


def save_kb(entries: list[KBEntry], path: str = "knowledge_base.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([asdict(e) for e in entries], fh, indent=2)


def load_kb(path: str = "knowledge_base.json") -> list[KBEntry]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("Knowledge base JSON must contain a list.")
    return [KBEntry(**item) for item in data]
