"""Retrieval-mode-independent diagnosis with label-hidden evidence."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from knowledge_base import KBEntry


@dataclass
class Diagnosis:
    ranked_services: list[str]
    fault_type: str
    explanation: str
    citations: list[str] = field(default_factory=list)
    raw: str = ""

    @property
    def root_cause_service(self) -> str:
        return self.ranked_services[0] if self.ranked_services else "unknown"


def _build_prompt(query_summary: str, retrieved: list[tuple[KBEntry, float]]) -> str:
    evidence = []
    for i, (entry, score) in enumerate(retrieved, start=1):
        # Never expose root_cause_service or fault_type from KB metadata.
        evidence.append(f"[E{i}] Similar historical telemetry:\n{entry.summary}")
    evidence_text = "\n\n".join(evidence) if evidence else "(No historical evidence retrieved.)"
    return (
        "You are diagnosing a microservice incident from telemetry. "
        "Ground your answer only in the current telemetry and the evidence below. "
        "Historical evidence contains no verified labels. Do not assume its "
        "root cause; infer from symptoms. Do not invent service names.\n\n"
        f"CURRENT INCIDENT:\n{query_summary}\n\n"
        f"HISTORICAL TELEMETRY EVIDENCE:\n{evidence_text}\n\n"
        "Return only valid JSON with keys ranked_services (array, most likely first), "
        "fault_type (string or unknown), explanation (string), citations (array "
        "containing only evidence tags such as E1). If evidence is insufficient, "
        "return an empty ranked_services array.\n"
        '{"ranked_services":[],"fault_type":"unknown","explanation":"",'
        '"citations":[]}'
    )


def _parse_diagnosis(text: str) -> Diagnosis:
    raw = str(text)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        return Diagnosis([], "unknown", "Could not parse model JSON.", [], raw)
    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return Diagnosis([], "unknown", "Model returned invalid JSON.", [], raw)
    if not isinstance(obj, dict):
        return Diagnosis([], "unknown", "Model JSON must be an object.", [], raw)
    services = obj.get("ranked_services", [])
    if isinstance(services, str):
        services = [services]
    if not isinstance(services, list):
        services = []
    clean_services = []
    for service in services:
        name = str(service).strip()
        if name and name.casefold() not in {x.casefold() for x in clean_services}:
            clean_services.append(name)
    citations = obj.get("citations", [])
    if isinstance(citations, str):
        citations = [citations]
    if not isinstance(citations, list):
        citations = []
    clean_citations = [str(c).strip() for c in citations
                       if re.fullmatch(r"E\d+", str(c).strip())]
    return Diagnosis(clean_services, str(obj.get("fault_type", "unknown")),
                     str(obj.get("explanation", "")), clean_citations, raw)


def make_ollama_llm(model: str = "llama3.2:3b"):
    import ollama
    def llm(prompt: str) -> str:
        return ollama.generate(model=model, prompt=prompt)["response"]
    return llm


class DiagnosisEngine:
    def __init__(self, llm_fn: Callable[[str], str] | None = None,
                 model: str = "llama3.2:3b", runs: int = 1):
        if runs < 1:
            raise ValueError("runs must be at least 1")
        self._llm_fn, self._model, self.runs = llm_fn, model, runs

    def _llm(self):
        if self._llm_fn is None:
            self._llm_fn = make_ollama_llm(self._model)
        return self._llm_fn

    def diagnose(self, query_summary: str,
                 retrieved: list[tuple[KBEntry, float]]) -> Diagnosis:
        prompt = _build_prompt(query_summary, retrieved)
        results = [_parse_diagnosis(self._llm()(prompt)) for _ in range(self.runs)]
        if self.runs == 1:
            return results[0]
        from collections import Counter
        votes = Counter(d.root_cause_service for d in results if d.ranked_services)
        winner = votes.most_common(1)[0][0] if votes else "unknown"
        return next((d for d in results if d.root_cause_service == winner), results[0])
