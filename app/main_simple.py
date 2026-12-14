import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb import query_rag


def query_simple(question, embedding, top_k, thinking, experiment):
    try:
        return query_rag("simple", question, embedding, top_k, thinking, experiment)
    except (RuntimeError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc


gui = gr.Interface(
    fn=query_simple,
    inputs=[
        gr.Textbox(label="Question", lines=2),
        gr.Dropdown(choices=[("MiniLM", "minilm"), ("Nomic (ingest first)", "nomic")], value="minilm", label="Embedding model"),
        gr.Dropdown(choices=[1, 3, 4], value=1, label="Top-k (retrieved chunks)"),
        gr.Checkbox(value=False, label="Enable thinking"),
        gr.Dropdown(choices=["DEMO", "WARMUP"], value="DEMO", label="Experiment"),
    ],
    outputs=[gr.Textbox(label="Answer", lines=5), gr.Textbox(label="Context Used", lines=8), gr.Textbox(label="Run details", lines=5)],
    examples=[["Who founded TechFlow?"], ["How can I reset my password?"], ["What is TechFlow's Wi-Fi password?"]],
    title="Simple RAG — Company Policy",
    description="Lab 07 | ChromaDB + Qwen3.5:4b | Thinking OFF by default. Four company facts.",
    flagging_mode="never", analytics_enabled=False,
)

if __name__ == "__main__":
    gui.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=8000, share=False)
