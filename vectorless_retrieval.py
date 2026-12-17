"""Label-independent hierarchical lexical retrieval.

The tree is derived only from observable incident-summary text. Ground-truth
root-cause service and fault labels are never used to build or navigate it.
This is a deterministic symptom-indexed tree with lexical ranking, not RAPTOR.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from knowledge_base import KBEntry, load_kb

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_+-]*", re.I)
_STOP = {"the", "and", "with", "from", "that", "this", "were", "was",
         "into", "during", "after", "before", "around", "services",
         "service", "baseline", "peak", "other", "anomalies"}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP]


def _signal_key(summary: str) -> str:
    """Extract an observable metric family and direction from the summary."""
    first = summary.splitlines()[0] if summary else ""
    metric_match = re.search(r"Primary anomaly:\s*([\w.-]+)", first, re.I)
    direction_match = re.search(r"\b(rose|fell|increased|decreased)\b", first, re.I)
    metric = metric_match.group(1).lower() if metric_match else "unspecified_metric"
    direction = direction_match.group(1).lower() if direction_match else "unspecified_direction"
    # Remove service identity from the metric name; retain its metric family.
    metric = metric.rsplit("_", 1)[-1] if "_" in metric else metric
    return f"{metric} | {direction}"


@dataclass
class TreeNode:
    heading: str
    children: list["TreeNode"] = field(default_factory=list)
    entries: list[KBEntry] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return not self.children


def build_tree(entries: list[KBEntry]) -> TreeNode:
    """Build root -> observable symptom group -> entries; never inspect labels."""
    root = TreeNode("root")
    groups: dict[str, list[KBEntry]] = {}
    for entry in entries:
        groups.setdefault(_signal_key(entry.summary), []).append(entry)
    for heading in sorted(groups):
        root.children.append(TreeNode(heading, entries=sorted(
            groups[heading], key=lambda e: e.entry_id)))
    return root


def _lexical_score(query: str, document: str) -> float:
    q = Counter(_tokens(query))
    d = Counter(_tokens(document))
    if not q or not d:
        return 0.0
    overlap = sum(min(count, d[token]) for token, count in q.items())
    # Bounded overlap score; deterministic and independent of labels.
    return overlap / max(1, sum(q.values()))


def keyword_chooser(query: str, headings: list[str]) -> str:
    if not headings:
        raise ValueError("No child headings available")
    q = set(_tokens(query))
    def score(h: str) -> tuple[int, str]:
        return (len(q.intersection(_tokens(h))), h)
    return max(headings, key=score)


def make_ollama_chooser(model: str = "llama3.2:3b"):
    import ollama

    def choose(query: str, headings: list[str]) -> str:
        if not headings:
            raise ValueError("No child headings available")
        prompt = (
            "Choose the symptom category best supported by the telemetry. "
            "Do not infer a root-cause label. Return exactly one listed option.\n"
            f"Telemetry summary:\n{query[:5000]}\n"
            f"Options: {headings}\nOption:"
        )
        answer = ollama.generate(model=model, prompt=prompt)["response"].strip()
        for heading in headings:
            if answer.casefold() == heading.casefold():
                return heading
        # Invalid LLM output must not silently select the first branch.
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
        self.tree = build_tree(list(entries))
        return self

    def retrieve(self, query_summary: str, k: int = 5) -> list[tuple[KBEntry, float]]:
        if self.tree is None:
            raise RuntimeError("call build() first")
        if k <= 0:
            raise ValueError("k must be positive")
        if not self.tree.children:
            return []
        headings = [c.heading for c in self.tree.children]
        chosen = self._chooser()(query_summary, headings)
        node = next((c for c in self.tree.children if c.heading == chosen), None)
        if node is None:
            node = next(c for c in self.tree.children
                        if c.heading == keyword_chooser(query_summary, headings))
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
        results = retriever.retrieve(entries[0].summary, k=5)
        print("Path:", " -> ".join(retriever.last_path))
        for entry, score in results:
            print(f"{score:.3f} {entry.entry_id}")
