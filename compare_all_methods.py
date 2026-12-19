
from pathlib import Path
import csv
import re

ROOT = Path("results")

METHOD_DIRS = {
    "Vector RAG": ROOT / "vector_rag_results",
    "Vectorless RAG": ROOT / "vectorless_rag_results",
    "LLM-only": ROOT / "llm_only_results",
}

EXPECTED_CASES = {
    "RE1-OB": 75,
    "RE1-SS": 25,
    "RE1-TT": 25,
    "RE2-OB": 18,
    "RE2-SS": 18,
    "RE2-TT": 18,
    "RE3-OB": 6,
    "RE3-SS": 6,
    "RE3-TT": 6,
}

def load_results(directory):
    results = {}

    for subset, expected in EXPECTED_CASES.items():
        matches = list(directory.glob(f"*{subset}.csv"))

        if len(matches) != 1:
            raise RuntimeError(
                f"{directory}: expected one CSV for {subset}, "
                f"found {len(matches)}"
            )

        with matches[0].open(
            newline="", encoding="utf-8-sig"
        ) as file:
            rows = list(csv.DictReader(file))

        if len(rows) != expected:
            raise RuntimeError(
                f"{matches[0]}: expected {expected} rows, "
                f"found {len(rows)}"
            )

        results[subset] = rows

    return results


all_results = {
    method: load_results(directory)
    for method, directory in METHOD_DIRS.items()
}

print("\nTEST SPLIT CONSISTENCY")
print("=" * 65)

reference_method = "Vector RAG"
split_match = True

for method, datasets in all_results.items():
    for subset in EXPECTED_CASES:
        reference = {
            row["case"] for row in
            all_results[reference_method][subset]
        }
        current = {
            row["case"] for row in datasets[subset]
        }

        if reference != current:
            split_match = False
            print(f"MISMATCH: {method} / {subset}")

print(
    "All three methods use identical test cases."
    if split_match else
    "Test split mismatch detected."
)


print("\nWEIGHTED BENCHMARK RESULTS")
print("=" * 65)

for method, datasets in all_results.items():
    rows = [
        row
        for subset in EXPECTED_CASES
        for row in datasets[subset]
    ]

    successful = [
        row for row in rows
        if row["evaluation_status"] == "success"
    ]

    failed = len(rows) - len(successful)
    total = len(rows)

    if not successful:
        print(f"{method}: No successful cases")
        continue

    ac1 = sum(int(r["ac_at_1"]) for r in successful)
    ac3 = sum(int(r["ac_at_3"]) for r in successful)
    ac5 = sum(int(r["ac_at_5"]) for r in successful)

    n = len(successful)

    print(f"\n{method}")
    print(f"Cases: {total}")
    print(f"Successful: {n}")
    print(f"Failed: {failed}")
    print(f"Execution success: {n / total * 100:.2f}%")
    print(f"AC@1: {ac1}/{n} = {ac1 / n * 100:.2f}%")
    print(f"AC@3: {ac3}/{n} = {ac3 / n * 100:.2f}%")
    print(f"AC@5: {ac5}/{n} = {ac5 / n * 100:.2f}%")


print("\nLLM-ONLY INFRASTRUCTURE PREDICTION AUDIT")
print("=" * 65)

llm_rows = [
    row
    for subset in EXPECTED_CASES
    for row in all_results["LLM-only"][subset]
    if row["evaluation_status"] == "success"
]

pattern = re.compile(
    r"(\d{1,3}[-.]){3}\d{1,3}|"
    r"compute\.internal|"
    r"^gke-|"
    r"^ip-",
    re.IGNORECASE
)

suspicious = [
    row for row in llm_rows
    if pattern.search(row["predicted_service"])
]

print(f"Successful LLM predictions: {len(llm_rows)}")
print(f"Infrastructure-like predictions: {len(suspicious)}")

for row in suspicious:
    print(
        f"{row['case']} | "
        f"True: {row['true_service']} | "
        f"Predicted: {row['predicted_service']}"
    )

print("\nAudit complete.")
