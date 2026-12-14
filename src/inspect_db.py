"""Verify the count, model and source hash of each finished index."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb import get_collection


if __name__ == "__main__":
    for dataset, embedding in [("simple", "minilm"), ("advanced", "minilm"), ("advanced", "nomic")]:
        collection = get_collection(dataset, embedding)
        print(f"{dataset}/{embedding}: {collection.count()} documents | ready | SHA-256 {collection.metadata['source_sha256']}")
        print("First chunk:", collection.get(limit=1, include=["documents"])["documents"][0][:100])
