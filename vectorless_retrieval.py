"""Label-independent symptom-indexed lexical retrieval.

The tree is built from observable metric families and directions only.
It does not use ground-truth labels and is not RAPTOR.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from knowledge_base import KBEntry, load_kb
from anamoly_detection import metric_family

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_+-]*", re.I)
_STOP = {
    "the", "and", "with", "from", "that", "this", "were", "was",
    "into", "during", "after", "before", "around", "services",
    "service", "baseline", "peak", "other", "anomalies", "incident",
    "candidate", "primary", "metric", "families", "detection", "severity",
}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP]


def _signal_key(summary: str) -> str:
    """Extract observable metric family and direction, not service identity."""
    first = summary.splitlines()[1] if summary.startswith("INCIDENT CANDIDATE") and len(summary.splitlines()) > 1 else summary.splitlines()[0] if summary else ""
    match = re.search(r"Primary anomaly:\s*([\w.-]+)", first, re.I)
    direction = re.search(r"\b(rose|fell|increased|decreased)\b", first, re.I)
    metric = metric_family(match.group(1)) if match else "unspecified"
    trend = direction.group(1).lower() if direction else "unspecified"
    return f"{metric}|{trend}"


@dataclass
class TreeNode:
    heading: str
    children: list["TreeNode"] = field(default_factory=list)
    entries: list[KBEntry] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return not self.children


def build_tree(entries: list[KBEntry]) -> TreeNode:
    root = TreeNode("root")
    groups: dict[str, list[KBEntry]] = {}
    for entry in entries:
        # Each summary may contain multiple candidate incidents. Index it under
        # each observed family/direction so retrieval can find a useful match.
        keys = set()
        for line in entry.summary.splitlines():
            if "Primary anomaly:" in line:
                keys.add(_signal_key(line))
        if not keys:
            keys.add(_signal_key(entry.summary))
        for heading in sorted(keys):
            groups.setdefault(heading, []).append(entry)
    for heading in sorted(groups):
        unique = {entry.entry_id: entry for entry in groups[heading]}
        root.children.append(TreeNode(
            heading, entries=sorted(unique.values(), key=lambda e: e.entry_id)
        ))
    return root


def _lexical_score(query: str, document: str) -> float:
    q = Counter(_tokens(query))
    d = Counter(_tokens(document))
    if not q or not d:
        return 0.0
    overlap = sum(min(count, d[token]) for token, count in q.items())
    return overlap / max(1, sum(q.values()))


def keyword_chooser(query: str, headings: list[str]) -> str:
    if not headings:
        raise ValueError("No child headings available")
    return max(headings, key=lambda h: (_lexical_score(query, h), h))


def make_ollama_chooser(model: str = "llama3.2:3b"):
    import ollama

    def choose(query: str, headings: list[str]) -> str:
        if not headings:
            raise ValueError("No child headings available")
        prompt = (
            "Choose the symptom category best supported by the telemetry. "
            "Return exactly one listed option and do not infer root-cause labels.\n"
            f"Telemetry summary:\n{query[:5000]}\nOptions: {headings}\nOption:"
        )
        answer = ollama.generate(model=model, prompt=prompt)["response"].strip()
        for heading in headings:
            if answer.casefold() == heading.casefold():
                return heading
        return keyword_chooser(query, headings)
    return choose


class VectorlessRetriever:
    def __init__(self, choose_fn=None, model: str = "llama3.2:3b"):
        self._choose_fn = choose_fn
        self._model = model
        self.tree: TreeNode | None = None
        self.last_path: list[str] = []

    def _chooser(self):
        if self._choose_fn is None:
            self._choose_fn = make_ollama_chooser(self._model)
        return self._choose_fn

    def build(self, entries: list[KBEntry]) -> "VectorlessRetriever":
        if not entries:
            raise ValueError("Cannot build a vectorless index from an empty knowledge base.")
        self.tree = build_tree(list(entries))
        return self

    def retrieve(self, query_summary: str, k: int = 5) -> list[tuple[KBEntry, float]]:
        if self.tree is None:
            raise RuntimeError("call build() first")
        if k <= 0:
            raise ValueError("k must be positive")
        if not self.tree.children:
            return []

        headings = [child.heading for child in self.tree.children]
        # Select a branch with observable symptom features, then score every
        # entry indexed under that branch. The LLM chooser remains optional.
        chosen = self._chooser()(query_summary, headings)
        node = next((child for child in self.tree.children if child.heading == chosen), None)
        if node is None:
            node = next(child for child in self.tree.children
                        if child.heading == keyword_chooser(query_summary, headings))
        self.last_path = [node.heading]
        ranked = sorted(
            ((entry, _lexical_score(query_summary, entry.summary)) for entry in node.entries),
            key=lambda pair: (-pair[1], pair[0].entry_id),
        )
        return ranked[:k]


if __name__ == "__main__":
    entries = load_kb("knowledge_base.json")
    retriever = VectorlessRetriever(model="llama3.2:3b").build(entries)
    if entries:
        for entry, score in retriever.retrieve(entries[0].summary, k=5):
            print(f"{score:.3f} {entry.entry_id}")
