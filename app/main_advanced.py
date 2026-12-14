import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb import QUESTIONS, query_rag


def query_advanced(question, embedding, top_k, thinking, experiment):
    try:
        return query_rag("advanced", question, embedding, top_k, thinking, experiment)
    except (RuntimeError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc


gui = gr.Interface(
    fn=query_advanced,
    inputs=[
        gr.Textbox(label="Question", lines=3),
        gr.Dropdown(choices=[("Nomic", "nomic"), ("MiniLM", "minilm")], value="nomic", label="Embedding model"),
        gr.Dropdown(choices=[1, 3, 5], value=3, label="Top-k (retrieved chunks)"),
        gr.Checkbox(value=False, label="Enable thinking"),
        gr.Dropdown(choices=["A", "B", "C", "D", "E", "WARMUP", "DEMO"], value="A", label="Experiment"),
    ],
    outputs=[gr.Textbox(label="Answer", lines=6), gr.Textbox(label="Context Used", lines=12), gr.Textbox(label="Run details", lines=5)],
    examples=[[q] for q in QUESTIONS.values()],
    title="Advanced RAG — Frankenstein Comparison",
    description=(
        "Qwen3.5:4b for every run. A: Nomic/k3/OFF | B: MiniLM/k3/OFF | "
        "C: Nomic/k1/OFF | D: Nomic/k5/OFF | E: Nomic/k3/ON. "
        "Use WARMUP once per configuration, then ask all three example questions under A–E."
    ),
    flagging_mode="never", analytics_enabled=False,
)

if __name__ == "__main__":
    gui.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=8001, share=False)
