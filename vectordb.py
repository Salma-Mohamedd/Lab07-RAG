"""Shared helpers for the original lab's two ingestion scripts and two apps."""

import csv
import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import chromadb
import requests

ROOT = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"
GENERATION_MODEL = "qwen3.5:4b"
EMBEDDINGS = {"minilm": "all-MiniLM-L6-v2", "nomic": "nomic-embed-text"}
DATASETS = {"simple": "policy", "advanced": "frankenstein"}
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 2048}
QUESTIONS = {
    "Q1": "Who was Henry Clerval, and how did he help Victor when Victor was ill?",
    "Q2": "How did Elizabeth Lavenza become part of Victor's family?",
    "Q3": "Who is Robert Walton writing his letters to?",
}
EXPERIMENTS = {
    "A": ("nomic", 3, False),
    "B": ("minilm", 3, False),
    "C": ("nomic", 1, False),
    "D": ("nomic", 5, False),
    "E": ("nomic", 3, True),
}
LOG_LOCK = threading.Lock()


def ollama_post(endpoint, payload, timeout=600):
    try:
        response = requests.post(
            OLLAMA_URL + endpoint, json=payload, timeout=(10, timeout)
        )
    except requests.ConnectionError as exc:
        raise RuntimeError("Cannot reach Ollama. Open Ollama or run: ollama serve") from exc
    except requests.Timeout as exc:
        raise RuntimeError("Ollama timed out. Wait for the model, then retry.") from exc
    if not response.ok:
        raise RuntimeError(f"Ollama {response.status_code}: {response.text[:500]}")
    data = response.json()
    if data.get("error"):
        raise RuntimeError(str(data["error"]))
    return data


@lru_cache(maxsize=1)
def minilm_model():
    # First use downloads the model from Hugging Face; later runs use its cache.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def embed(texts, embedding, query=False):
    if embedding == "minilm":
        return minilm_model().encode(texts, normalize_embeddings=True).tolist()
    if embedding == "nomic":
        # Nomic's model card recommends different prefixes for documents/queries.
        prefix = "search_query: " if query else "search_document: "
        result = ollama_post("/api/embed", {
            "model": EMBEDDINGS[embedding],
            "input": [prefix + text for text in texts],
            "truncate": False,
            "keep_alive": "10m",
        })
        vectors = result.get("embeddings", [])
        if len(vectors) != len(texts):
            raise RuntimeError("Ollama returned an unexpected number of embeddings.")
        return vectors
    raise ValueError(f"Unknown embedding: {embedding}")


@lru_cache(maxsize=4)
def db_client(dataset, embedding):
    if dataset not in DATASETS or embedding not in EMBEDDINGS:
        raise ValueError("Invalid dataset or embedding.")
    return chromadb.PersistentClient(path=str(ROOT / f"db_{dataset}" / embedding))


def source_path(dataset):
    return ROOT / "docs" / ("company_policy.txt" if dataset == "simple" else "frankenstein.txt")


def source_hash(dataset):
    return hashlib.sha256(source_path(dataset).read_bytes()).hexdigest()


def chunk_text(text, chunk_size=1000, overlap=50):
    """Lab-style character chunks; stop at EOF and always advance."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size > overlap >= 0.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            newline = text.rfind("\n", start, end)
            # Do not let a nearby newline make the next iteration go backwards.
            if newline + 1 > start + overlap:
                end = newline + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def ingest_documents(dataset, embedding, documents):
    client = db_client(dataset, embedding)
    # Rebuild only this lab index. Re-running cannot append duplicate chunks.
    if DATASETS[dataset] in [c.name for c in client.list_collections()]:
        client.delete_collection(DATASETS[dataset])
    collection = client.create_collection(
        name=DATASETS[dataset], embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"ready": False, "embedding": embedding, "source_sha256": source_hash(dataset)},
    )
    for start in range(0, len(documents), 32):
        batch = documents[start:start + 32]
        vectors = embed(batch, embedding)
        collection.add(
            ids=[f"chunk_{i:04d}" for i in range(start, start + len(batch))],
            documents=batch, embeddings=vectors,
        )
        print(f"  {embedding}: {min(start + 32, len(documents))}/{len(documents)}", flush=True)
    collection.modify(metadata={
        "ready": True, "embedding": embedding, "source_sha256": source_hash(dataset),
        "chunk_count": len(documents), "chunk_size": 1000 if dataset == "advanced" else 0,
        "overlap": 50 if dataset == "advanced" else 0,
    })
    print(f"Done: db_{dataset}/{embedding} — {collection.count()} documents.")


def get_collection(dataset, embedding):
    try:
        collection = db_client(dataset, embedding).get_collection(
            DATASETS[dataset], embedding_function=None
        )
    except chromadb.errors.NotFoundError as exc:
        script = "ingest.py" if dataset == "simple" else "ingest_advanced.py"
        raise RuntimeError(f"Index missing. Run: python src/{script} --embedding {embedding}") from exc
    meta = collection.metadata or {}
    if not meta.get("ready"):
        raise RuntimeError("Ingestion did not finish. Rerun the ingestion script.")
    if meta.get("source_sha256") != source_hash(dataset):
        raise RuntimeError("Source file changed. Rebuild the index before comparing.")
    return collection


def save_result(record):
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    (directory / f"{record['run_id']}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Keep the CSV easy to review in Excel; JSON keeps full context and settings.
    columns = [
        "run_id", "timestamp_utc", "dataset", "experiment", "question_id", "question",
        "embedding", "top_k", "thinking", "model", "retrieval_s", "generation_s",
        "total_s", "ollama_load_s", "status", "answer", "context_ids",
        "answer_score_0_to_2", "context_sufficient_0_or_1", "notes",
    ]
    row = {key: record.get(key, "") for key in columns}
    row["context_ids"] = ";".join(c["id"] for c in record["chunks"])
    csv_path = directory / "runs.csv"
    with LOG_LOCK:
        new_file = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def query_rag(dataset, question, embedding, top_k, thinking, experiment):
    question = question.strip()
    top_k = int(top_k)
    thinking = bool(thinking)
    if not question:
        raise ValueError("Enter a question first.")
    if dataset == "advanced" and experiment in EXPERIMENTS:
        if (embedding, top_k, thinking) != EXPERIMENTS[experiment]:
            raise ValueError(f"Settings do not match experiment {experiment}. Check the guide/table.")
        if question not in QUESTIONS.values():
            raise ValueError("For A–E, click one of the three exact example questions below the form.")
    started = time.perf_counter()
    collection = get_collection(dataset, embedding)
    if not 1 <= top_k <= collection.count():
        raise ValueError(f"Top-k must be 1–{collection.count()} for this dataset.")

    # 1. Retrieve: the query uses the same embedding model as this index.
    result = collection.query(
        query_embeddings=embed([question], embedding, query=True), n_results=top_k,
        include=["documents", "distances"],
    )
    chunks = [
        {"id": cid, "text": doc, "cosine_distance": float(distance)}
        for cid, doc, distance in zip(
            result["ids"][0], result["documents"][0], result["distances"][0]
        )
    ]
    context = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    retrieval_s = time.perf_counter() - started

    # 2. Augment: identical instructions for every comparison setting.
    prompt = (
        "Answer the question using only the supplied context. "
        "If the context does not support an answer, say: "
        "'The provided context does not contain enough information.' "
        "Use at most three sentences. Cite supporting chunk IDs in square brackets.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    # 3. Generate: thinking is an API setting, separate from the final answer.
    gen_start = time.perf_counter()
    response = ollama_post("/api/chat", {
        "model": GENERATION_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "think": thinking, "stream": False, "options": OPTIONS, "keep_alive": "10m",
    })
    generation_s = time.perf_counter() - gen_start
    message = response.get("message", {})
    answer = message.get("content", "").strip()
    status = "ok"
    if response.get("done_reason") == "length":
        status = "token_limit"
    elif not answer:
        status = "empty_answer"
    elif thinking and not message.get("thinking"):
        status = "thinking_not_observed"
    elif not thinking and message.get("thinking"):
        status = "thinking_off_not_respected"
    if not answer:
        answer = "No final answer returned. See status below; do not score this as a completed answer."
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    record = {
        "run_id": run_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset, "experiment": experiment,
        "question_id": next((k for k, v in QUESTIONS.items() if question == v), "CUSTOM"),
        "question": question, "embedding": embedding, "embedding_model": EMBEDDINGS[embedding],
        "top_k": top_k, "thinking": thinking, "model": GENERATION_MODEL, "options": OPTIONS,
        "source_sha256": source_hash(dataset),
        "retrieval_s": round(retrieval_s, 4), "generation_s": round(generation_s, 4),
        "total_s": round(time.perf_counter() - started, 4),
        "ollama_load_s": round(response.get("load_duration", 0) / 1e9, 4),
        "done_reason": response.get("done_reason", "unknown"), "status": status,
        "thinking_output_present": bool(message.get("thinking", "")),
        "answer": answer, "chunks": chunks,
    }
    save_result(record)
    details = (
        f"Experiment {experiment} | {record['question_id']} | {EMBEDDINGS[embedding]} | "
        f"k={top_k} | thinking={'ON' if thinking else 'OFF'}\n"
        f"Retrieval {retrieval_s:.2f}s | Generation {generation_s:.2f}s | "
        f"Total {record['total_s']:.2f}s | Ollama load {record['ollama_load_s']:.2f}s\n"
        f"Status: {status} | Thinking output observed: {record['thinking_output_present']}\n"
        f"Saved: results/{run_id}.json and results/runs.csv"
    )
    return answer, context, details
