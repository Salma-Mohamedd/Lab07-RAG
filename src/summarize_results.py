"""Compare saved attempts, including token-limit failures under the fixed budget."""
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb import EXPERIMENTS, OPTIONS, QUESTIONS, ROOT, source_hash


def main():
    csv_path = ROOT / "results" / "runs.csv"
    if not csv_path.exists():
        raise SystemExit("No runs yet. Follow RUN_GUIDE.md and run experiments A–E first.")
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # When a question was retried, use its latest submitted run consistently.
    selected = {}
    for row in rows:
        if row["dataset"] == "advanced" and row["experiment"] in EXPERIMENTS and row["question_id"] in QUESTIONS:
            selected[(row["experiment"], row["question_id"])] = row
    problems = []
    records = {}
    for experiment, settings in EXPERIMENTS.items():
        for question_id in QUESTIONS:
            key = (experiment, question_id)
            row = selected.get(key)
            if row is None:
                problems.append(f"Missing: {experiment}/{question_id}")
                continue
            record = json.loads((ROOT / "results" / f"{row['run_id']}.json").read_text(encoding="utf-8"))
            if record["status"] not in {"ok", "token_limit", "empty_answer"}:
                problems.append(f"Investigate {experiment}/{question_id}: status {record['status']}")
            if (record["embedding"], record["top_k"], record["thinking"]) != settings:
                problems.append(f"Wrong settings: {experiment}/{question_id}")
            if record["options"] != OPTIONS or record["source_sha256"] != source_hash("advanced"):
                problems.append(f"Different generation settings or source: {experiment}/{question_id}; rerun all A–E consistently.")
            try:
                context_score = int(row["context_sufficient_0_or_1"])
                if record["status"] in {"token_limit", "empty_answer"}:
                    # A failed attempt is an observed outcome, not a missing run.
                    # Keep any partial answer in the JSON; award no completed-answer points.
                    if row["answer_score_0_to_2"].strip() not in {"", "0"}:
                        raise ValueError
                    answer_score = 0
                else:
                    answer_score = int(row["answer_score_0_to_2"])
                if answer_score not in [0, 1, 2] or context_score not in [0, 1]:
                    raise ValueError
            except (ValueError, KeyError):
                problems.append(
                    f"Enter valid scores in runs.csv: {experiment}/{question_id}. "
                    "Context must be 0/1; completed answers must be 0/1/2; "
                    "token-limit or empty answers must be blank or 0."
                )
                continue
            records[key] = (record, answer_score, context_score)
    if problems:
        raise SystemExit("Comparison is not complete:\n" + "\n".join(problems))
    for q in QUESTIONS:
        a_context = [(c["id"], c["text"]) for c in records[("A", q)][0]["chunks"]]
        e_context = [(c["id"], c["text"]) for c in records[("E", q)][0]["chunks"]]
        if a_context != e_context:
            raise SystemExit(f"A/{q} and E/{q} retrieved different context. Rerun both with the same unchanged Nomic index.")
    text = [
        "# Lab 07 — RAG comparison", "",
        "Measured on the same three Frankenstein questions. Latest attempt per question/configuration. Warm-ups and demos excluded.", "",
        f"All attempts use the same generation limit: {OPTIONS['num_predict']} tokens. "
        "Token-limit and empty-answer attempts are incomplete and receive 0 answer points. "
        "Their retrieved context is still graded separately. Reported times include incomplete attempts.", "",
        "| Run | Embedding | Top-k | Thinking | Finished /3 | Answer points /6 | Sufficient context /3 | Mean retrieval s | Mean generation s | Mean total s |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for experiment, (embedding, top_k, thinking) in EXPERIMENTS.items():
        values = [records[(experiment, q)] for q in QUESTIONS]
        means = {key: statistics.mean(v[0][key] for v in values) for key in ["retrieval_s", "generation_s", "total_s"]}
        text.append(
            f"| {experiment} | {embedding} | {top_k} | {'ON' if thinking else 'OFF'} | "
            f"{sum(v[0]['status'] == 'ok' for v in values)} | "
            f"{sum(v[1] for v in values)} | {sum(v[2] for v in values)} | "
            f"{means['retrieval_s']:.2f} | {means['generation_s']:.2f} | {means['total_s']:.2f} |"
        )
    text += [
        "", "## Interpretation — fill after reviewing the table", "",
        "- Embeddings (A vs B): [which gave better evidence/answers, and what example supports this?]",
        "- Top-k (C vs A vs D): [did extra chunks add useful evidence or irrelevant material?]",
        "- Thinking (A vs E): [compare finished answers, answer points and latency under the same token limit; report any token-limit failures.]",
        "- Chosen setting: [state the setting and your measured reason; a tie is acceptable.]", "",
        "## Limits", "",
        "This is a small classroom evaluation, with one measured run per question and manual scoring. "
        "Latency includes local embedding/query work and generation; model loading can affect it. "
        "MiniLM runs through Sentence Transformers on CPU; Nomic runs through Ollama. "
        "These timings compare these two local setups, not model architectures in isolation. "
        "Do not compare raw vector distances across embedding models as accuracy scores. "
        "A token-limit failure describes this configuration under this budget; it does not show "
        "what the model would answer with a larger budget. A faster incomplete attempt is not "
        "a faster successful answer.", "",
        "## Incomplete attempts", "",
    ]
    incomplete = [
        (experiment, q, records[(experiment, q)][0])
        for experiment in EXPERIMENTS for q in QUESTIONS
        if records[(experiment, q)][0]["status"] != "ok"
    ]
    if incomplete:
        for experiment, q, record in incomplete:
            text.append(
                f"- {experiment}/{q}: **{record['status']}**, {record['total_s']:.2f}s total; "
                f"0 completed-answer points. [Saved attempt](results/{record['run_id']}.json)."
            )
    else:
        text.append("None. All 15 selected attempts returned normally.")
    text += [
        "",
        "## Evidence", "",
    ]
    for experiment in EXPERIMENTS:
        for q in QUESTIONS:
            record = records[(experiment, q)][0]
            text.append(f"- {experiment}/{q}: [saved run](results/{record['run_id']}.json)")
    (ROOT / "COMPARISON.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(
        f"Created COMPARISON.md from 15 scored attempts, including {len(incomplete)} incomplete "
        "attempt(s). Fill its interpretation bullets."
    )


if __name__ == "__main__":
    main()
