"""Deterministic case-level history/test splitting with strict validation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from data_loader import Case


def dataset_tag(dataset_root: str) -> str:
    return os.path.basename(os.path.normpath(dataset_root)).lower().replace(" ", "-")


def case_key(case: Case) -> str:
    return f"{case.service_fault_dir}/{case.case_id}"


def _stratify_value(case: Case, stratify_by: str) -> str:
    if stratify_by == "fault_type":
        return case.fault_type
    if stratify_by == "service_fault":
        return case.service_fault_dir
    raise ValueError(f"Unknown stratify_by: {stratify_by}")


def make_split(cases: list[Case], test_frac: float = 0.2, seed: int = 42,
               stratify_by: str = "service_fault"):
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1.")
    keys = [case_key(c) for c in cases]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate case keys detected.")
    rng = np.random.default_rng(seed)
    groups = {}
    for case in cases:
        groups.setdefault(_stratify_value(case, stratify_by), []).append(case)
    history, test = [], []
    for key in sorted(groups):
        group = sorted(groups[key], key=case_key)
        order = rng.permutation(len(group))
        shuffled = [group[i] for i in order]
        if len(shuffled) == 1:
            history.extend(shuffled)
        else:
            n_test = max(1, min(round(len(shuffled) * test_frac), len(shuffled)-1))
            test.extend(shuffled[:n_test])
            history.extend(shuffled[n_test:])
    if {case_key(c) for c in history} & {case_key(c) for c in test}:
        raise RuntimeError("History/test overlap detected.")
    return history, test


def save_split(history, test, path, seed, test_frac, stratify_by):
    h, t = sorted(case_key(c) for c in history), sorted(case_key(c) for c in test)
    if set(h) & set(t):
        raise ValueError("History/test overlap detected.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"version": 2, "seed": seed, "test_frac": test_frac,
                   "stratify_by": stratify_by, "history": h, "test": t},
                  fh, indent=2)


def load_split(cases: list[Case], path: str):
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    history_keys, test_keys = payload.get("history"), payload.get("test")
    if not isinstance(history_keys, list) or not isinstance(test_keys, list):
        raise ValueError(f"Invalid split file: {path}")
    if set(history_keys) & set(test_keys):
        raise ValueError("Saved split contains history/test overlap.")
    if len(history_keys) != len(set(history_keys)) or len(test_keys) != len(set(test_keys)):
        raise ValueError("Saved split contains duplicate case keys.")
    by_key = {case_key(c): c for c in cases}
    saved = set(history_keys) | set(test_keys)
    current = set(by_key)
    missing, extra = saved-current, current-saved
    if missing or extra:
        raise ValueError(
            f"Saved split does not match discovered dataset. "
            f"Missing cases={len(missing)}, new cases={len(extra)}. "
            "Use a new split filename or deliberately regenerate the split."
        )
    return [by_key[k] for k in history_keys], [by_key[k] for k in test_keys]


def get_or_create_split(cases, path="split.json", test_frac=0.2, seed=42,
                        stratify_by="service_fault"):
    if not cases:
        raise ValueError("Cannot split an empty dataset.")
    if os.path.exists(path):
        return load_split(cases, path)
    history, test = make_split(cases, test_frac, seed, stratify_by)
    save_split(history, test, path, seed, test_frac, stratify_by)
    return history, test


def summarize_split(history, test):
    print(f"History: {len(history)} | Test: {len(test)}")
    for label in sorted({c.fault_type for c in history + test}):
        print(f"{label:<12} history={sum(c.fault_type == label for c in history):>4} "
              f"test={sum(c.fault_type == label for c in test):>4}")
