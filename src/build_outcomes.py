"""Step 1: for every question compute the context features and the outcome of every action.

    python src/build_outcomes.py                 # real run: features + one generation per (question, k)  (needs a GPU)
    python src/build_outcomes.py --proxy         # fast debugging mode: BM25 only, no language model

Outputs (in results/): features.csv (one row per question) and outcomes.csv (one row per question and k).
The real run is resumable: rows already written to outcomes.csv are skipped when you start it again.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, compute_features          # noqa: E402
from retrieve import load_chunks, BM25Retriever          # noqa: E402
from rewards import KS, is_refusal, key_coverage, is_correct  # noqa: E402

OUT_COLS = ["id", "k", "answer", "refused", "coverage", "correct", "gold_in_topk"]


def load_done(path):
    if not Path(path).exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(int(r["id"]), int(r["k"])) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--features", default="results/features.csv")
    ap.add_argument("--outcomes", default="results/outcomes.csv")
    ap.add_argument("--proxy", action="store_true", help="BM25 only, answers replaced by 'gold page in top-k' (debugging)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    questions = json.load(open(args.questions, encoding="utf-8"))
    if args.limit:
        questions = questions[:args.limit]
    Path(args.features).parent.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks()
    bm25 = BM25Retriever(chunks)
    if args.proxy:
        dense = bm25                       # stand-in so the pipeline can be tested without models
    else:
        from retrieve import DenseRetriever
        dense = DenseRetriever(chunks)

    # ---- features (cheap) ----
    with open(args.features, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id"] + FEATURES)
        for q in questions:
            feats, _, _ = compute_features(q["question"], dense, bm25)
            w.writerow([q["id"]] + [f"{feats[k]:.6f}" for k in FEATURES])
    print(f"features written for {len(questions)} questions -> {args.features}")

    # ---- outcomes ----
    done = load_done(args.outcomes)
    new_file = not Path(args.outcomes).exists()
    rag = None
    if not args.proxy:
        from rag import RAG
        rag = RAG(dense)
    with open(args.outcomes, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        if new_file:
            w.writeheader()
        todo = [(q, k) for q in questions for k in KS if (q["id"], k) not in done]
        print(f"{len(todo)} (question, k) pairs to run, {len(done)} already done")
        for n, (q, k) in enumerate(todo, 1):
            gold = set(q["gold_sources"])
            if args.proxy:
                hits = dense.search(q["question"], k=k)
                answer = ""
                refused = False
                in_topk = any(h["source"] in gold for h in hits)
                coverage = 1.0 if (q["answerable"] and in_topk) else 0.0
            else:
                answer, hits = rag.answer(q["question"], k=k, max_new_tokens=args.max_new_tokens)
                refused = is_refusal(answer)
                in_topk = any(h["source"] in gold for h in hits)
                coverage = key_coverage(answer, q["key_terms"]) if q["answerable"] else 0.0
            w.writerow({"id": q["id"], "k": k, "answer": answer.replace("\r", " "), "refused": int(refused),
                        "coverage": f"{coverage:.3f}", "correct": int(is_correct(q["answerable"], refused, coverage)),
                        "gold_in_topk": int(in_topk) if q["answerable"] else ""})
            if n % 10 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}", flush=True)
    print("done ->", args.outcomes)


if __name__ == "__main__":
    main()
