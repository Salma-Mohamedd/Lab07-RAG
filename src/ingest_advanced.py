"""Create separate indexes over identical Frankenstein chunks."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb import EMBEDDINGS, chunk_text, ingest_documents, source_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", choices=[*EMBEDDINGS, "both"], default="both")
    args = parser.parse_args()
    # Fixed local copy of the same Gutenberg book used by the original lab.
    text = source_path("advanced").read_text(encoding="utf-8-sig")
    documents = chunk_text(text, chunk_size=1000, overlap=50)
    print(f"Frankenstein: {len(documents)} chunks; 1000 characters, 50 overlap.")
    for embedding in EMBEDDINGS if args.embedding == "both" else [args.embedding]:
        ingest_documents("advanced", embedding, documents)


if __name__ == "__main__":
    main()
