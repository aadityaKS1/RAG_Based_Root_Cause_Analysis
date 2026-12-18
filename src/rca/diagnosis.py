
from __future__ import annotations

import json
import requests


def _normalize_scores(scores):
    if not scores:
        return {}

    positive_scores = {
        key: max(0.0, float(value))
        for key, value in scores.items()
    }

    maximum = max(positive_scores.values(), default=0.0)

    if maximum <= 0:
        return {key: 0.0 for key in positive_scores}

    return {
        key: value / maximum
        for key, value in positive_scores.items()
    }


def _historical_scores(retrieved):
    """
    Calculate similarity-weighted historical service scores.
    """
    scores = {}
    weights = {}

    for entry, similarity in retrieved:
        similarity = max(0.0, float(similarity))

        if similarity <= 0:
            continue

        for service, value in entry.get("service_scores", []):
            value = max(0.0, float(value))

            scores[service] = (
                scores.get(service, 0.0) + similarity * value
            )

            weights[service] = (
                weights.get(service, 0.0) + similarity
            )

    return {
        service: scores[service] / weights[service]
        for service in scores
        if weights[service] > 0
    }


def local_rank(
    query: str,
    retrieved: list,
    candidates: list[str],
    current_service_scores=None,
    current_weight=0.5,
):
    """
    Rank services using current telemetry and historical evidence.

    This is a deterministic hybrid ranking baseline.

    current_weight controls the contribution of current telemetry.
    Historical evidence receives the remaining weight.
    """
    current_weight = float(current_weight)

    if not 0.0 <= current_weight <= 1.0:
        raise ValueError("current_weight must be between 0 and 1")

    current_scores = {
        service: float(value)
        for service, value in (current_service_scores or [])
    }

    historical_scores = _historical_scores(retrieved)

    current_normalized = _normalize_scores(current_scores)
    historical_normalized = _normalize_scores(historical_scores)

    all_candidates = set(candidates)
    all_candidates.update(current_scores)
    all_candidates.update(historical_scores)

    final_scores = {}

    for service in all_candidates:
        current = current_normalized.get(service, 0.0)
        historical = historical_normalized.get(service, 0.0)

        if current_scores and historical_scores:
            score = (
                current_weight * current
                + (1.0 - current_weight) * historical
            )

        elif current_scores:
            score = current

        elif historical_scores:
            score = historical

        else:
            score = 0.0

        final_scores[service] = float(score)

    ranked = sorted(
        final_scores,
        key=lambda service: (
            -final_scores[service],
            service,
        ),
    )

    return ranked


def ollama_diagnosis(
    query: str,
    retrieved: list,
    candidates: list[str],
    model="llama3.2:3b",
    url="http://localhost:11434",
):
    """
    Ask the LLM for an independent diagnosis.

    Unlike ollama_explanation, this function does not receive
    or preserve a precomputed ranking.
    """
    evidence = "\n\n".join(
        f"Historical case {i + 1} "
        f"(similarity {similarity:.3f}):\n"
        f"{entry.get('summary', '')}"
        for i, (entry, similarity) in enumerate(retrieved)
    )

    if not evidence:
        evidence = "No historical evidence retrieved."

    prompt = f"""You are an SRE root-cause analysis assistant.

Identify the most likely affected service using only the
supplied current telemetry and historical evidence.

Candidate services:
{candidates}

Current telemetry:
{query}

Historical evidence:
{evidence}

Rules:
- Select only a service from the candidate list.
- Do not invent telemetry or historical observations.
- Distinguish evidence from assumptions.
- If evidence is insufficient, return unknown.
- Do not use ground-truth labels.

Return valid JSON with these keys:
likely_service
alternatives
rationale
confidence

Confidence must be low, medium, or high.
Alternatives must be a list.
"""

    response = requests.post(
        f"{url.rstrip('/')}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        },
        timeout=180,
    )

    response.raise_for_status()

    raw = response.json().get("response", "{}")

    result = json.loads(raw)

    likely = result.get("likely_service", "unknown")

    if likely not in candidates:
        likely = "unknown"

    alternatives = result.get("alternatives", [])

    if not isinstance(alternatives, list):
        alternatives = []

    alternatives = [
        service for service in alternatives
        if service in candidates and service != likely
    ]

    confidence = str(
        result.get("confidence", "low")
    ).lower()

    if confidence not in {"low", "medium", "high"}:
        confidence = "low"

    return {
        "likely_service": likely,
        "alternatives": alternatives[:4],
        "rationale": str(result.get("rationale", "")),
        "confidence": confidence,
    }


def ollama_explanation(
    query: str,
    retrieved: list,
    ranked: list[str],
    model="llama3.2:3b",
    url="http://localhost:11434",
):
    """
    Generate an explanation for an existing deterministic ranking.

    This does not perform independent diagnosis.
    """
    evidence = "\n\n".join(
        f"Evidence {i + 1} (similarity {score:.3f}):\n"
        f"{entry.get('summary', '')}"
        for i, (entry, score) in enumerate(retrieved)
    ) or "No historical evidence retrieved."

    prompt = f"""You are an SRE root-cause analysis assistant.

Explain the supplied service ranking using only the evidence.

Ranking:
{ranked}

Current telemetry:
{query}

Historical evidence:
{evidence}

Do not change the ranking.
Do not invent facts.

Return JSON with:
likely_service
alternatives
rationale
confidence
"""

    response = requests.post(
        f"{url.rstrip('/')}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        },
        timeout=180,
    )

    response.raise_for_status()

    raw = response.json().get("response", "{}")
    result = json.loads(raw)

    result["likely_service"] = ranked[0] if ranked else "unknown"
    result["alternatives"] = ranked[1:5]

    return result


def diagnose(
    query,
    retrieved,
    candidates,
    use_ollama=False,
    model="llama3.2:3b",
    url="http://localhost:11434",
    current_service_scores=None,
    current_weight=0.5,
):
    ranked = local_rank(
        query,
        retrieved,
        candidates,
        current_service_scores,
        current_weight,
    )

    result = {
        "likely_service": ranked[0] if ranked else "unknown",
        "alternatives": ranked[1:5],
        "rationale": (
            "Ranked using current telemetry and historical evidence."
        ),
        "confidence": "low" if not retrieved else "medium",
    }

    if use_ollama:
        try:
            explanation = ollama_explanation(
                query,
                retrieved,
                ranked,
                model,
                url,
            )

            result.update(explanation)

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            result["rationale"] += (
                f" Ollama explanation unavailable: {exc}"
            )
            result["confidence"] = "low"

    return result, ranked
