import argparse
from rca.pipeline import run
from rca.config import Settings

def main():
    parser = argparse.ArgumentParser(description="Prototype4 multi-dataset RCA pipeline")
    parser.add_argument("dataset_root", help="For example data/RE2/RE2-OB")
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test test cases")
    parser.add_argument("--ollama", action="store_true", help="Add local Ollama explanation")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    settings = Settings(ollama_model=args.model)
    run(args.dataset_root, settings=settings, limit=args.limit,
        use_ollama=args.ollama, output=args.output)

if __name__ == "__main__":
    main()
