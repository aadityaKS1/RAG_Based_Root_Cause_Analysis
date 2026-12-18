from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    baseline_seconds: int = 300
    incident_seconds: int = 180
    min_baseline_points: int = 10
    top_metrics: int = 20
    top_services: int = 10
    test_fraction: float = 0.2
    random_seed: int = 42
    retrieval_k: int = 5
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
