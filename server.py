from __future__ import annotations

from pathlib import Path
import sys

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.rca.config import Settings
from src.rca.data import discover_cases
from src.rca.diagnosis import diagnose, ollama_diagnosis
from src.rca.pipeline import analyze_case
from src.rca.retrieval import CaseRetriever
from src.rca.split import make_split
from src.rca.structured_retrieval import StructuredCaseRetriever

DATA_ROOT = ROOT / "data"
settings = Settings()

app = FastAPI(title="Diagnova API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    dataset: str = Field(pattern=r"^RE[1-3]$")
    subset: str = Field(pattern=r"^RE[1-3]-(OB|SS|TT)$")
    case_id: str = Field(min_length=1, max_length=300)
    method: str = Field(pattern=r"^(vector|vectorless|llm_only)$")
    explain: bool = False


def get_subset_root(dataset: str, subset: str) -> Path:
    if subset[:3] != dataset or subset not in {f"{dataset}-{kind}" for kind in ("OB", "SS", "TT")}:
        raise HTTPException(status_code=400, detail="Invalid dataset/subset combination.")
    path = (DATA_ROOT / dataset / subset).resolve()
    if not path.is_relative_to(DATA_ROOT.resolve()) or not path.is_dir():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset}/{subset}")
    return path


def get_split(root: Path, cases):
    split_path = root / f"prototype4_split_{root.name.lower()}.json"
    return make_split(cases, split_path, settings.test_fraction, settings.random_seed)


@app.get("/api/health")
def health():
    try:
        response = requests.get(f"{settings.ollama_url.rstrip('/')}/api/tags", timeout=3)
        response.raise_for_status()
        models = [m.get("name") for m in response.json().get("models", [])]
        ollama = {"status": "online", "models": models}
    except requests.RequestException:
        ollama = {"status": "offline", "models": []}
    return {"api": "online", "ollama": ollama, "data_directory": DATA_ROOT.is_dir()}


@app.get("/api/datasets")
def list_datasets():
    if not DATA_ROOT.is_dir():
        raise HTTPException(status_code=404, detail="The repository data/ directory was not found.")
    datasets = []
    for dataset_dir in sorted(DATA_ROOT.glob("RE[1-3]")):
        subsets = sorted(
            p.name for p in dataset_dir.glob(f"{dataset_dir.name}-*")
            if p.is_dir() and p.name in {f"{dataset_dir.name}-{k}" for k in ("OB", "SS", "TT")}
        )
        if subsets:
            datasets.append({"name": dataset_dir.name, "subsets": subsets})
    return {"datasets": datasets}


@app.get("/api/cases")
def list_cases(dataset: str, subset: str):
    root = get_subset_root(dataset, subset)
    try:
        cases = discover_cases(root)
        _, test_cases = get_split(root, cases)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Only the held-out test partition is selectable. Ground-truth labels
    # are not returned as diagnosis inputs or response fields.
    return {
        "dataset": dataset,
        "subset": subset,
        "cases": [
            {
                "case_id": f"{case.folder.parent.name}/{case.case_id}",
                "display_id": f"{case.folder.parent.name}/{case.case_id}",
            }
            for case in test_cases
        ],
    }


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    root = get_subset_root(request.dataset, request.subset)
    try:
        cases = discover_cases(root)
        history, test_cases = get_split(root, cases)
        selected = next(
            (
                case for case in test_cases
                if f"{case.folder.parent.name}/{case.case_id}" == request.case_id
            ),
            None,
        )
        if selected is None:
            raise HTTPException(
                status_code=404,
                detail="Case not found in the saved test split. Select a listed test case.",
            )

        current = analyze_case(selected, settings)
        current_scores = current.get("service_scores", [])
        candidates = sorted({service for service, _ in current_scores})

        retrieved = []
        history_services = set()

        if request.method != "llm_only":
            history_entries = []
            for historical_case in history:
                try:
                    historical = analyze_case(historical_case, settings)
                    if historical.get("features"):
                        history_entries.append({
                            "summary": historical["summary"],
                            "service_scores": historical["service_scores"],
                            "features": historical["features"],
                            "case_id": f"{historical_case.folder.parent.name}/{historical_case.case_id}",
                        })
                except Exception:
                    # Match the evaluation pipeline's policy of skipping
                    # unusable history cases rather than aborting the run.
                    continue

            if not history_entries:
                raise HTTPException(
                    status_code=422,
                    detail="No usable historical training cases were found for this subset.",
                )

            history_services = {
                service
                for entry in history_entries
                for service, _ in entry.get("service_scores", [])
            }

            if request.method == "vector":
                retriever = CaseRetriever().fit(history_entries)
                retrieved = retriever.retrieve(current["summary"], settings.retrieval_k)
            else:
                retriever = StructuredCaseRetriever().fit(history_entries)
                retrieved = retriever.retrieve(current.get("features", []), settings.retrieval_k)

            candidates = sorted(history_services | set(candidates))
            diagnosis_result, ranked = diagnose(
                current["summary"],
                retrieved,
                candidates,
                use_ollama=request.explain,
                model=settings.ollama_model,
                url=settings.ollama_url,
                current_service_scores=current_scores,
            )
        else:
            # LLM-only receives current telemetry and candidates only.
            diagnosis_result = ollama_diagnosis(
                query=current["summary"],
                retrieved=[],
                candidates=candidates,
                model=settings.ollama_model,
                url=settings.ollama_url,
            )
            ranked = []
            likely = diagnosis_result.get("likely_service", "unknown")
            if likely in candidates:
                ranked.append(likely)
            for service in diagnosis_result.get("alternatives", []):
                if service in candidates and service not in ranked:
                    ranked.append(service)

        retrieved_payload = [
            {
                "case_id": entry.get("case_id", "historical case"),
                "score": round(float(score), 4),
                "summary": entry.get("summary", ""),
            }
            for entry, score in retrieved
        ]

        return {
            "dataset": request.dataset,
            "subset": request.subset,
            "case_id": request.case_id,
            "method": request.method,
            "diagnosis": {
                "likely_service": diagnosis_result.get("likely_service", ranked[0] if ranked else "unknown"),
                "ranked_services": ranked,
                "rationale": diagnosis_result.get("rationale", ""),
                "confidence": diagnosis_result.get("confidence", "low"),
            },
            "telemetry": {
                "summary": current.get("summary", ""),
                "service_scores": [
                    {"service": service, "score": round(float(score), 4)}
                    for service, score in current_scores
                ],
                "features": current.get("features", []),
                "unreliable_features": current.get("unreliable_features", []),
            },
            "retrieval": {
                "enabled": request.method != "llm_only",
                "count": len(retrieved_payload),
                "cases": retrieved_payload,
            },
            "explanation_requested": request.explain,
        }
    except HTTPException:
        raise
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama is unavailable. Start Ollama and confirm model {settings.ollama_model} is installed. {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
