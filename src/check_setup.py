"""Read-only checks before building the indexes."""
import importlib.metadata
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests
from vectordb import GENERATION_MODEL, OLLAMA_URL, ollama_post


def main():
    print("Python:", platform.python_version())
    if sys.version_info[:2] != (3, 12):
        print("This package was prepared for Python 3.12; use a fresh 3.12 environment.")
    for name in ["chromadb", "gradio", "sentence-transformers", "torch", "transformers"]:
        print(name, importlib.metadata.version(name))
    try:
        version = requests.get(OLLAMA_URL + "/api/version", timeout=10)
        version.raise_for_status()
        tags = requests.get(OLLAMA_URL + "/api/tags", timeout=10)
        tags.raise_for_status()
    except requests.RequestException as exc:
        raise SystemExit("Cannot reach Ollama. Open Ollama, then retry; or run ollama serve in another terminal.") from exc
    print("Ollama:", version.json().get("version"))
    names = {m["name"] for m in tags.json().get("models", [])}
    missing = []
    for name in [GENERATION_MODEL, "nomic-embed-text"]:
        exists = name in names or name + ":latest" in names
        print(name, "OK" if exists else "MISSING")
        if not exists:
            missing.append(name)
    if missing:
        raise SystemExit("Run these commands, then check again:\n" + "\n".join("ollama pull " + name for name in missing))
    info = ollama_post("/api/show", {"model": GENERATION_MODEL}, timeout=30)
    print("Generation model capabilities:", info.get("capabilities", "not reported"))
    print("Thinking metadata:", info.get("thinking", "not reported by this Ollama version"))
    print("Ready. MiniLM downloads automatically during the first ingestion.")


if __name__ == "__main__":
    main()
