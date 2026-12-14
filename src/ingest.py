"""Create the simple policy index; run from the project root."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb import EMBEDDINGS, ingest_documents, source_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", choices=[*EMBEDDINGS, "both"], default="minilm")
    args = parser.parse_args()
    documents = [line.strip() for line in source_path("simple").read_text(encoding="utf-8").splitlines() if line.strip()]
    for embedding in EMBEDDINGS if args.embedding == "both" else [args.embedding]:
        ingest_documents("simple", embedding, documents)


if __name__ == "__main__":
    main()
