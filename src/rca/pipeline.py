
from __future__ import annotations

from pathlib import Path
import csv
import json

from .config import Settings
from .data import discover_cases
from .features import extract_features, enrich_with_logs_traces
from .split import make_split
from .retrieval import CaseRetriever
from .structured_retrieval import StructuredCaseRetriever
from .diagnosis import diagnose, ollama_diagnosis


def analyze_case(case, settings: Settings):
    df = case.metrics()

    result = extract_features(
        df,
        case.inject_time,
        baseline_seconds=settings.baseline_seconds,
        incident_seconds=settings.incident_seconds,
        min_baseline_points=settings.min_baseline_points,
        top_metrics=settings.top_metrics,
    )

    start = case.inject_time
    end = (
        start + settings.incident_seconds
        if start is not None
        else None
    )

    summary = enrich_with_logs_traces(
        result["summary"],
        case.logs(),
        case.traces(),
        start,
        end,
    )

    return {
        "summary": summary,
        "features": result.get("features", []),
        "service_scores": result.get("service_scores", []),
        "unreliable_features": result.get(
            "unreliable_features", []
        ),
    }


def serialize_evidence(retrieved):
    """Preserve retrieved historical evidence for later verification."""
    evidence = []

    for entry, score in retrieved:
        evidence.append({
            "summary": entry.get("summary", ""),
            "similarity": float(score),
            "case_id": str(entry.get("case_id", "")),
        })

    return json.dumps(evidence, ensure_ascii=False)


def run(
    dataset_root,
    settings=None,
    limit=None,
    use_ollama=False,
    output=None,
    method="vector",
):
    settings = settings or Settings()

    valid_methods = {"vector", "vectorless", "llm_only"}

    if method not in valid_methods:
        raise ValueError(
            f"Unknown method: {method}. "
            "Choose vector, vectorless, or llm_only."
        )

    cases = discover_cases(dataset_root)

    if len(cases) < 3:
        raise RuntimeError(
            f"Need at least 3 cases; discovered {len(cases)} "
            f"in {dataset_root}"
        )

    root = Path(dataset_root)

    split_path = root / (
        f"prototype4_split_{root.name.lower()}.json"
    )

    history, test = make_split(
        cases,
        split_path,
        settings.test_fraction,
        settings.random_seed,
    )

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        test = test[:limit]

    print(f"Method: {method}")
    print(
        f"Discovered {len(cases)} cases; "
        f"history={len(history)}, test={len(test)}"
    )

    # LLM-only must not process or retrieve historical cases.
    history_entries = []
    history_failures = []
    history_services = set()
    retriever = None

    if method != "llm_only":

        # Build historical evidence using training cases only.
        for case in history:
            try:
                result = analyze_case(case, settings)

                if result["features"]:
                    history_entries.append({
                        "summary": result["summary"],
                        "service_scores": result["service_scores"],
                        "features": result["features"],
                        "case_id": str(case.folder),
                    })

            except Exception as exc:
                history_failures.append({
                    "case": str(case.folder),
                    "error": str(exc),
                })

                print(f"[history skip] {case.folder}: {exc}")

        if not history_entries:
            raise RuntimeError(
                "No usable history entries. "
                "Check metrics and injection timestamps."
            )

        # Select historical retrieval method.
        if method == "vector":
            retriever = CaseRetriever().fit(history_entries)
        else:
            retriever = StructuredCaseRetriever().fit(
                history_entries
            )

        history_services = {
            service
            for entry in history_entries
            for service, _ in entry.get("service_scores", [])
        }

    else:
        print("LLM-only mode: historical retrieval disabled.")

    rows = []
    test_failures = []

    for index, case in enumerate(test, 1):
        try:
            result = analyze_case(case, settings)

            # Preserve the exact current telemetry summary.
            telemetry_evidence = result["summary"]

            if method == "llm_only":

                # Candidate services come only from current telemetry.
                candidates = sorted({
                    service
                    for service, _ in result.get(
                        "service_scores", []
                    )
                })

                # No historical cases are retrieved or supplied.
                retrieved = []

                diagnosis_result = ollama_diagnosis(
                    query=result["summary"],
                    retrieved=[],
                    candidates=candidates,
                    model=settings.ollama_model,
                    url=settings.ollama_url,
                )

                ranked = []

                likely = diagnosis_result.get(
                    "likely_service", "unknown"
                )

                if likely in candidates:
                    ranked.append(likely)

                alternatives = diagnosis_result.get(
                    "alternatives", []
                )

                for service in alternatives:
                    if (
                        service in candidates
                        and service not in ranked
                    ):
                        ranked.append(service)

            else:

                # Retrieve historical cases using selected method.
                if method == "vector":
                    retrieved = retriever.retrieve(
                        result["summary"],
                        settings.retrieval_k,
                    )
                else:
                    retrieved = retriever.retrieve(
                        result["features"],
                        settings.retrieval_k,
                    )

                candidates = sorted(
                    history_services
                    | {
                        service
                        for service, _ in result.get(
                            "service_scores", []
                        )
                    }
                )

                diagnosis_result, ranked = diagnose(
                    result["summary"],
                    retrieved,
                    candidates,
                    use_ollama=use_ollama,
                    model=settings.ollama_model,
                    url=settings.ollama_url,
                    current_service_scores=result.get(
                        "service_scores", []
                    ),
                )

            predicted = ranked[0] if ranked else "unknown"

            row = {
                "method": method,
                "dataset": case.dataset,
                "subset": case.subset,
                "case": (
                    f"{case.service}_{case.fault}/{case.case_id}"
                ),
                "true_service": case.service,
                "predicted_service": predicted,
                "ranked_services": " | ".join(ranked),
                "retrieved_cases": len(retrieved),

                "ac_at_1": int(case.service in ranked[:1]),
                "ac_at_3": int(case.service in ranked[:3]),
                "ac_at_5": int(case.service in ranked[:5]),

                # Generated explanation.
                "rationale": diagnosis_result.get(
                    "rationale", ""
                ),

                # Evidence used for explanation verification.
                "telemetry_evidence": telemetry_evidence,
                "historical_evidence": serialize_evidence(
                    retrieved
                ),

                "confidence": diagnosis_result.get(
                    "confidence", "low"
                ),

                "unreliable_metric_count": len(
                    result.get("unreliable_features", [])
                ),

                "evaluation_status": "success",
                "error": "",
            }

            rows.append(row)

            print(
                f"[{index}/{len(test)}] "
                f"{row['case']} -> {predicted}"
            )

        except Exception as exc:
            error = str(exc)

            test_failures.append({
                "dataset": case.dataset,
                "subset": case.subset,
                "case": (
                    f"{case.service}_{case.fault}/{case.case_id}"
                ),
                "error": error,
            })

            rows.append({
                "method": method,
                "dataset": case.dataset,
                "subset": case.subset,
                "case": (
                    f"{case.service}_{case.fault}/{case.case_id}"
                ),
                "true_service": case.service,
                "predicted_service": "error",
                "ranked_services": "",
                "retrieved_cases": 0,
                "ac_at_1": 0,
                "ac_at_3": 0,
                "ac_at_5": 0,
                "rationale": "",
                "telemetry_evidence": "",
                "historical_evidence": "[]",
                "confidence": "low",
                "unreliable_metric_count": 0,
                "evaluation_status": "failed",
                "error": error,
            })

            print(
                f"[{index}/{len(test)}] "
                f"[test failed] {case.folder}: {error}"
            )

    successful_rows = [
        row for row in rows
        if row["evaluation_status"] == "success"
    ]

    if not successful_rows:
        raise RuntimeError(
            "No test cases completed successfully."
        )

    out = Path(
        output
        or f"prototype4_{method}_{root.name.lower()}_results.csv"
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "method",
        "dataset",
        "subset",
        "case",
        "true_service",
        "predicted_service",
        "ranked_services",
        "retrieved_cases",
        "ac_at_1",
        "ac_at_3",
        "ac_at_5",
        "rationale",
        "telemetry_evidence",
        "historical_evidence",
        "confidence",
        "unreliable_metric_count",
        "evaluation_status",
        "error",
    ]

    with out.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as fh:

        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    total_test = len(test)
    successful = len(successful_rows)
    failed = len(test_failures)

    ac1 = sum(
        row["ac_at_1"] for row in successful_rows
    ) / successful

    ac3 = sum(
        row["ac_at_3"] for row in successful_rows
    ) / successful

    ac5 = sum(
        row["ac_at_5"] for row in successful_rows
    ) / successful

    print("\nEvaluation results")
    print("------------------")
    print(f"Method: {method}")
    print(f"Total test cases: {total_test}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {successful / total_test:.3f}")
    print(f"AC@1: {ac1:.3f}")
    print(f"AC@3: {ac3:.3f}")
    print(f"AC@5: {ac5:.3f}")
    print(f"\nResults saved to: {out.resolve()}")

    if test_failures:
        failure_path = out.with_name(
            out.stem + "_failures.csv"
        )

        with failure_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as fh:

            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "dataset",
                    "subset",
                    "case",
                    "error",
                ],
            )

            writer.writeheader()
            writer.writerows(test_failures)

        print(
            f"Failure report saved to: "
            f"{failure_path.resolve()}"
        )

    return rows
