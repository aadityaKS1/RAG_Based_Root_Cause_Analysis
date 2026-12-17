"""Controlled evaluation of no-retrieval, vector, and vectorless diagnosis."""
from __future__ import annotations

import argparse
import csv
import os

from data_loader import discover_cases, Case
from anamoly_detection import detect_anomalous_points, form_incidents
from incident_summary import build_case_summary
from data_split import get_or_create_split, dataset_tag
from knowledge_base import build_knowledge_base
from vector_retrieval import VectorRetriever
from vectorless_retrieval import VectorlessRetriever
from Diagnosis import DiagnosisEngine

MODEL = "llama3.2:3b"
WINDOW = 60
THETA = 3.0
MIN_COLUMNS = 1
GAP_SECONDS = 60


def ac_at_k(ranked: list[str], true: str, k: int) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    return float(true in ranked[:k])


def avg_at_k(ranked: list[str], true: str, k: int = 5) -> float:
    return sum(ac_at_k(ranked, true, j) for j in range(1, k + 1)) / k


def citation_agreement_proxy(dx, retrieved) -> float | None:
    """Label-agreement proxy only; not a semantic faithfulness metric."""
    if not retrieved or not dx.citations:
        return None
    evidence = {f"E{i+1}": entry for i, (entry, _) in enumerate(retrieved)}
    cited = [evidence[c] for c in dx.citations if c in evidence]
    if not cited:
        return 0.0
    return sum(e.root_cause_service == dx.root_cause_service for e in cited) / len(cited)


def build_query(case: Case, buffer_seconds: int = 60) -> str | None:
    """Build test query with the same label-free pipeline used for KB entries."""
    df = case.load_metrics()
    anomalies = detect_anomalous_points(
        df, window=WINDOW, theta=THETA, min_columns=MIN_COLUMNS
    )
    incidents = form_incidents(anomalies, gap_seconds=GAP_SECONDS)
    return build_case_summary(
        incidents, df, buffer_seconds=buffer_seconds, max_incidents=5,
        logs_df=case.load_logs(), traces_df=case.load_traces(),
    )


def run_evaluation(dataset_root: str, model: str = MODEL, k: int = 5,
                   buffer_seconds: int = 60, limit: int | None = None,
                   vector_embed_fn=None, vectorless_choose_fn=None, llm_fn=None,
                   out_csv: str | None = None, split_path: str | None = None):
    if k < 1:
        raise ValueError("k must be at least 1")
    tag = dataset_tag(dataset_root)
    split_path = split_path or f"split_{tag}.json"
    if out_csv is None:
        prefix = "evaluation_smoke" if limit is not None else "evaluation_results"
        base = f"{prefix}_{tag}"
        out_csv = f"{base}.csv"
        if os.path.exists(out_csv):
            suffix = "_corrected" if limit is None else "_smoke_rerun"
            candidate = f"{base}{suffix}.csv"
            counter = 2
            while os.path.exists(candidate):
                candidate = f"{base}{suffix}_{counter}.csv"
                counter += 1
            out_csv = candidate
    cases = discover_cases(dataset_root)
    if not cases:
        raise RuntimeError(f"No cases found under {dataset_root!r}")
    history_cases, test_cases = get_or_create_split(cases, path=split_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        test_cases = test_cases[:limit]
    print(f"{len(cases)} cases -> {len(history_cases)} history, {len(test_cases)} test")

    kb = build_knowledge_base(history_cases, buffer_seconds=buffer_seconds, verbose=True)
    if not kb:
        raise RuntimeError("History split produced an empty knowledge base.")
    vector = VectorRetriever(embed_fn=vector_embed_fn).build(kb)
    vectorless = VectorlessRetriever(
        choose_fn=vectorless_choose_fn, model=model
    ).build(kb)
    engine = DiagnosisEngine(llm_fn=llm_fn, model=model)
    configs = ("no_retrieval", "vector", "vectorless")
    rows = []
    skipped = 0

    for n, case in enumerate(test_cases, 1):
        try:
            query = build_query(case, buffer_seconds)
            if not query:
                skipped += 1
                print(f"[skip] {case.service_fault_dir}/{case.case_id}: no incidents detected")
                continue
            row = {
                "dataset": tag,
                "case": f"{case.service_fault_dir}/{case.case_id}",
                "true_service": case.root_cause_service,
                "true_fault": case.fault_type,
            }
            for cfg in configs:
                retrieved = [] if cfg == "no_retrieval" else (
                    vector.retrieve(query, k=k) if cfg == "vector"
                    else vectorless.retrieve(query, k=k)
                )
                diagnosis = engine.diagnose(query, retrieved)
                ranked = diagnosis.ranked_services
                row[f"{cfg}_pred"] = ranked[0] if ranked else "unknown"
                for cutoff in (1, 3, 5):
                    row[f"{cfg}_ac{cutoff}"] = ac_at_k(
                        ranked, case.root_cause_service, cutoff
                    )
                row[f"{cfg}_avg5"] = avg_at_k(ranked, case.root_cause_service, 5)
                proxy = citation_agreement_proxy(diagnosis, retrieved)
                row[f"{cfg}_citation_agreement_proxy"] = "" if proxy is None else proxy
                valid_evidence_ids = {f"E{i+1}" for i in range(len(retrieved))}
                cited_valid = set(diagnosis.citations) & valid_evidence_ids
                row[f"{cfg}_citation_coverage"] = (
                    len(cited_valid) / len(retrieved) if retrieved else 0.0
                )
            rows.append(row)
            print(f"[{n}/{len(test_cases)}] {row['case']}: "
                  f"vector AC@1={row['vector_ac1']:.0f}, "
                  f"vectorless AC@1={row['vectorless_ac1']:.0f}")
        except Exception as exc:
            skipped += 1
            print(f"[skip] {case.service_fault_dir}/{case.case_id}: {exc}")

    if not rows:
        raise RuntimeError("No test cases produced evaluation rows.")
    _print_report(rows, configs)
    print(f"Evaluated={len(rows)}, skipped={skipped}")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Per-case results saved to {out_csv}")
    return rows


def _mean(values):
    valid = [float(v) for v in values if v not in ("", None)]
    return sum(valid) / len(valid) if valid else 0.0


def _print_report(rows, configs):
    print("\nRESULTS (mean over evaluated cases)")
    print(f"{'Configuration':<16}{'AC@1':>8}{'AC@3':>8}{'AC@5':>8}{'Avg@5':>8}")
    for cfg in configs:
        vals = [_mean([r[f"{cfg}_{metric}"] for r in rows])
                for metric in ("ac1", "ac3", "ac5", "avg5")]
        print(f"{cfg:<16}" + "".join(f"{v:>8.3f}" for v in vals))
    print("\nCitation agreement is a label-agreement proxy, not semantic faithfulness.")
    for cfg in configs:
        coverage = _mean([r[f"{cfg}_citation_coverage"] for r in rows])
        proxy_vals = [r[f"{cfg}_citation_agreement_proxy"] for r in rows]
        print(f"{cfg}: mean citation coverage={coverage:.3f}; "
              f"agreement proxy={_mean(proxy_vals):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate no-retrieval, vector, and vectorless diagnosis."
    )
    parser.add_argument("dataset_root", nargs="*", default=["data/RE1/RE1-OB"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Smoke-test limit; do not report as final.")
    parser.add_argument("--output", help="Output CSV path (default: evaluation_results_<dataset>.csv).")
    parser.add_argument("--split", help="Saved split JSON path.")
    args = parser.parse_args()

    all_rows = []
    configs = ("no_retrieval", "vector", "vectorless")
    for root in args.dataset_root:
        if not os.path.isdir(root):
            print(f"[skip] Dataset folder not found: {root}")
            continue
        try:
            output = args.output if len(args.dataset_root) == 1 else None
            split = args.split if len(args.dataset_root) == 1 else None
            all_rows.extend(run_evaluation(
                root, model=args.model, k=args.k, limit=args.limit,
                out_csv=output, split_path=split,
            ))
        except Exception as exc:
            print(f"[error] {root}: {exc}")
    if not all_rows:
        raise SystemExit("No datasets produced results. Check dataset paths and logs above.")
