
import json
from pathlib import Path

from sklearn.model_selection import train_test_split


def make_split(cases, path: str | Path, test_fraction=0.2, seed=42):
    path = Path(path)

    current_ids = {str(c.folder.resolve()) for c in cases}

    # Reuse a saved split only if it matches the current dataset
    # and the requested configuration.
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))

            history_ids = saved["history"]
            test_ids = saved["test"]

            valid_ids = set(history_ids) | set(test_ids)

            if (
                saved.get("seed") == seed
                and saved.get("test_fraction") == test_fraction
                and len(history_ids) + len(test_ids) == len(cases)
                and len(valid_ids) == len(cases)
                and valid_ids == current_ids
            ):
                by_id = {
                    str(c.folder.resolve()): c for c in cases
                }

                return (
                    [by_id[x] for x in history_ids],
                    [by_id[x] for x in test_ids],
                )

        except (KeyError, ValueError, TypeError, json.JSONDecodeError):
            pass

    labels = [f"{c.service}__{c.fault}" for c in cases]
    indices = list(range(len(cases)))

    counts = {
        label: labels.count(label)
        for label in set(labels)
    }

    test_count = int(len(cases) * test_fraction)
    train_count = len(cases) - test_count

    # Stratification requires at least one sample from every class
    # in both train and test partitions.
    can_stratify = (
        len(counts) > 1
        and min(counts.values()) >= 2
        and test_count >= len(counts)
        and train_count >= len(counts)
    )

    stratify = labels if can_stratify else None

    history_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=stratify,
        shuffle=True,
    )

    payload = {
        "seed": seed,
        "test_fraction": test_fraction,
        "stratified": can_stratify,
        "history": [
            str(cases[i].folder.resolve())
            for i in history_idx
        ],
        "test": [
            str(cases[i].folder.resolve())
            for i in test_idx
        ],
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    return (
        [cases[i] for i in history_idx],
        [cases[i] for i in test_idx],
    )
