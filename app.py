"""Demo: the learned policy decides how many chunks to use, or to abstain, for each question.

    python app.py          (after `python src/ingest.py`, and with models/linucb_final.json from run_experiments.py)
"""
import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import FEATURES, compute_features                       # noqa: E402
from rag import RAG                                                   # noqa: E402
from retrieve import BM25Retriever, DenseRetriever, load_chunks       # noqa: E402

policy = json.load(open("models/linucb_final.json"))
MU, SD, THETA = (np.array(policy[k]) for k in ("mean", "std", "theta"))
ACTIONS, KS = policy["actions"], policy["ks"]

chunks = load_chunks()
bm25, dense = BM25Retriever(chunks), DenseRetriever(chunks)
rag = RAG(dense)


def decide(question):
    """Features -> estimated reward of every action -> best action."""
    feats, _, _ = compute_features(question, dense, bm25)
    x = np.append((np.array([feats[k] for k in FEATURES]) - MU) / SD, 1.0)
    scores = THETA @ x
    return int(np.argmax(scores)), feats, scores


def ui_answer(question, compare_fixed):
    a, feats, scores = decide(question)
    name = ACTIONS[a]
    info = "\n".join(f"- {n}: {s:+.2f}" for n, s in zip(ACTIONS, scores))
    feat_txt = ", ".join(f"{k}={v:.2f}" for k, v in feats.items())
    if name == "abstain":
        decision = f"**Decision: abstain** - retrieval looks too weak to answer reliably.\n\nEstimated reward per action:\n{info}\n\n{feat_txt}"
        answer = "I don't know - this does not seem to be covered by the documentation."
    else:
        k = KS[a]
        decision = f"**Decision: answer using the top {k} chunk(s).**\n\nEstimated reward per action:\n{info}\n\n{feat_txt}"
        answer, _ = rag.answer(question, k=k)
    if compare_fixed:
        fixed, _ = rag.answer(question, k=4)
        answer += f"\n\n--- Fixed baseline (always 4 chunks) ---\n{fixed}"
    return decision, answer


def build_ui():
    kwargs = dict(
        fn=ui_answer,
        inputs=[gr.Textbox(label="Question about FastAPI", lines=2), gr.Checkbox(label="Also show the fixed k=4 baseline answer")],
        outputs=[gr.Markdown(label="Policy decision"), gr.Textbox(label="Answer", lines=10)],
        title="Adaptive retrieval depth and abstention (LinUCB)",
        examples=[["How do I raise a 404 error?", False], ["Who won the 2022 football World Cup?", False],
                  ["How do I add rate limiting to my API endpoints?", False]],
    )
    try:
        return gr.Interface(flagging_mode="never", **kwargs)
    except TypeError:
        return gr.Interface(allow_flagging="never", **kwargs)


if __name__ == "__main__":
    build_ui().launch()
