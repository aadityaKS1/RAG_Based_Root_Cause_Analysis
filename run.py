
import argparse

from src.rca.pipeline import run
from src.rca.config import Settings


def main():
    parser = argparse.ArgumentParser(
        description="Prototype4 multi-method RCA pipeline"
    )

    parser.add_argument(
        "dataset_root",
        help="For example: data/RE2/RE2-OB"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit test cases for smoke testing"
    )

    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Add Ollama explanation to the RAG diagnosis"
    )

    parser.add_argument(
        "--model",
        default="llama3.2:3b",
        help="Ollama model name"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path"
    )

    parser.add_argument(
        "--method",
        choices=["vector", "vectorless", "llm_only"],
        default="vector",
        help="RCA method to evaluate"
    )

    args = parser.parse_args()

    settings = Settings(
        ollama_model=args.model
    )

    run(
        args.dataset_root,
        settings=settings,
        limit=args.limit,
        use_ollama=args.ollama,
        output=args.output,
        method=args.method,
    )


if __name__ == "__main__":
    main()
