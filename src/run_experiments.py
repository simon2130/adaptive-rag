"""Step 2: learn the depth / abstention policy with LinUCB and compare it with baselines.

    python src/run_experiments.py                       # uses results/features.csv and results/outcomes.csv
Everything runs on the stored outcome table, so it takes seconds and needs no GPU.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bandit import (LinUCB, best_fixed, evaluate, fixed_policy, run_stream, standardize,       # noqa: E402
                    threshold_policy, tune_threshold)
from features import FEATURES                                                                    # noqa: E402
from rewards import ABSTAIN, ACTIONS, KS, PROFILES, is_correct, is_refusal, reward             # noqa: E402

CONF = FEATURES.index("dense_top1")
METRICS = ["reward", "correct_rate_answerable", "answer_precision", "hallucination_rate", "missed_rate", "avg_chunks"]


# ------------------------------------------------------------------ data
def load_tables(questions, features, outcomes):
    qs = {q["id"]: q for q in json.load(open(questions, encoding="utf-8"))}
    feats = {int(r["id"]): [float(r[k]) for k in FEATURES] for r in csv.DictReader(open(features, encoding="utf-8"))}
    outs = defaultdict(dict)
    for r in csv.DictReader(open(outcomes, encoding="utf-8")):
        qid = int(r["id"])
        if r["answer"] == "":                                   # proxy (debugging) rows have no answer text
            outs[qid][int(r["k"])] = (int(r["correct"]), int(r["refused"]))
            continue
        # Refusals and correctness are recomputed from the stored answer text, so an improved detector can be
        # applied without calling the language model again.
        refused = is_refusal(r["answer"])
        outs[qid][int(r["k"])] = (int(is_correct(qs[qid]["answerable"], refused, float(r["coverage"]))), int(refused))
    ids = [i for i in qs if i in feats and all(k in outs[i] for k in KS)]
    n = len(ids)
    correct = np.zeros((n, 4), int); refused = np.zeros((n, 4), int)
    for row, i in enumerate(ids):
        for a, k in enumerate(KS):
            correct[row, a], refused[row, a] = outs[i][k]
        refused[row, ABSTAIN] = 1                       # abstaining is a refusal that costs nothing
    return {"ids": ids, "X": np.array([feats[i] for i in ids]),
            "answerable": np.array([qs[i]["answerable"] for i in ids]),
            "category": np.array([qs[i]["category"] for i in ids]),
            "correct": correct, "refused": refused}


def reward_matrix(t, profile):
    R = np.zeros((len(t["ids"]), 4))
    for i in range(len(R)):
        for a in range(4):
            R[i, a] = reward(profile, t["answerable"][i], a, t["correct"][i, a], t["refused"][i, a])
    return R


def folds(answerable, n_folds, rng):
    fold = np.empty(len(answerable), int)
    for group in (answerable, ~answerable):                 # keep the answerable / unanswerable mix in every fold
        idx = rng.permutation(np.where(group)[0])
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


# ------------------------------------------------------------------ one cross-validation
def run_cv(t, R, alpha, seeds, n_folds=5, epochs=5, keep_actions=False):
    results = defaultdict(list); curves = defaultdict(list); chosen = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fold = folds(t["answerable"], n_folds, rng)
        for f in range(n_folds):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            (Xtr, Xte), _, _ = standardize(t["X"][tr], t["X"][te])
            order = np.concatenate([rng.permutation(len(tr)) for _ in range(epochs)])
            model, regret = run_stream(R[tr], Xtr, order, alpha)
            acts = {"LinUCB": np.array([model.choose(x, explore=False) for x in Xte])}
            for a, name in enumerate(ACTIONS):
                acts["always " + name] = fixed_policy(a)(te)
            acts["best fixed (tuned)"] = fixed_policy(best_fixed(R[tr][:, :3]))(te)
            tau, a_thr = tune_threshold(R[tr], t["X"][tr][:, CONF])
            acts["threshold rule (tuned)"] = threshold_policy(tau, a_thr, CONF)(t["X"][te])
            acts["random"] = rng.integers(0, 4, len(te))
            acts["oracle"] = R[te].argmax(1)
            for name, a in acts.items():
                results[name].append(evaluate(a, te, R, t))
            if keep_actions:
                chosen.append((te, acts))
            # learning curve on the training stream: cumulative regret of LinUCB vs. two references
            bf = best_fixed(R[tr][:, :3])
            curves["LinUCB"].append(np.cumsum(regret))
            curves["best fixed (tuned)"].append(np.cumsum(R[tr][order].max(1) - R[tr][order, bf]))
            curves["random"].append(np.cumsum(R[tr][order].max(1) - R[tr][order].mean(1)))
    L = min(len(c) for c in curves["LinUCB"])
    curves = {k: np.mean([c[:L] for c in v], 0) for k, v in curves.items()}
    return results, curves, chosen


def summarise(results):
    return {name: {m: (float(np.mean([r[m] for r in runs])), float(np.std([r[m] for r in runs]))) for m in METRICS}
            for name, runs in results.items()}


def write_table(path, summ):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")])
        for name, d in summ.items():
            w.writerow([name] + [f"{d[m][s]:.4f}" for m in METRICS for s in (0, 1)])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--features", default="results/features.csv")
    ap.add_argument("--outcomes", default="results/outcomes.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True); Path("models").mkdir(exist_ok=True)

    t = load_tables(args.questions, args.features, args.outcomes)
    n = len(t["ids"])
    print(f"{n} questions with complete outcomes ({t['answerable'].sum()} answerable, {(~t['answerable']).sum()} unanswerable)")
    R = reward_matrix(t, args.profile)
    print("mean reward of each action over all questions:", {a: round(float(v), 3) for a, v in zip(ACTIONS, R.mean(0))},
          "| oracle:", round(float(R.max(1).mean()), 3))

    # ---- main comparison ----
    results, curves, chosen = run_cv(t, R, args.alpha, args.seeds, epochs=args.epochs, keep_actions=True)
    summ = summarise(results)
    write_table(out / f"policy_comparison_{args.profile}.csv", summ)
    print(f"\n=== {args.profile} reward profile, alpha={args.alpha}, {args.seeds} seeds x 5 folds (held-out questions) ===")
    print(f"{'policy':26s}" + "".join(f"{m[:14]:>16s}" for m in METRICS))
    for name, d in summ.items():
        print(f"{name:26s}" + "".join(f"{d[m][0]:9.3f}±{d[m][1]:.2f}" for m in METRICS))

    # ---- what does LinUCB do per question category? ----
    cnt = defaultdict(lambda: np.zeros(4))
    for te, acts in chosen:
        for i, a in zip(te, acts["LinUCB"]):
            cnt[t["category"][i]][a] += 1
    with open(out / "linucb_actions_by_category.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["category"] + ACTIONS)
        for c, v in cnt.items():
            w.writerow([c] + [f"{x:.3f}" for x in v / v.sum()])

    # ---- sensitivity: alpha and reward profile ----
    alphas = [0.0, 0.1, 0.3, 0.5, 1.0, 2.0]
    rows = []
    for al in alphas:
        r, _, _ = run_cv(t, R, al, max(3, args.seeds // 2), epochs=args.epochs)
        rows.append((al, summarise(r)["LinUCB"]["reward"]))
    with open(out / "alpha_sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["alpha", "reward_mean", "reward_std"])
        for al, (m, s) in rows:
            w.writerow([al, f"{m:.4f}", f"{s:.4f}"])
    prof = {}
    for p in PROFILES:
        Rp = reward_matrix(t, p)
        r, _, _ = run_cv(t, Rp, args.alpha, max(3, args.seeds // 2), epochs=args.epochs)
        prof[p] = summarise(r)
    with open(out / "reward_profiles.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["profile", "policy", "reward_mean", "reward_std", "hallucination_rate", "missed_rate", "avg_chunks"])
        for p, s in prof.items():
            for name, d in s.items():
                w.writerow([p, name, f"{d['reward'][0]:.4f}", f"{d['reward'][1]:.4f}", f"{d['hallucination_rate'][0]:.4f}",
                            f"{d['missed_rate'][0]:.4f}", f"{d['avg_chunks'][0]:.3f}"])

    # ---- final model on all questions (used by the demo) ----
    rng = np.random.default_rng(0)
    (Xs,), mu, sd = (lambda r: ((r[0][0],), r[1], r[2]))(standardize(t["X"]))
    model, _ = run_stream(R, Xs, np.concatenate([rng.permutation(n) for _ in range(args.epochs)]), args.alpha)
    json.dump({"actions": ACTIONS, "ks": list(KS), "features": FEATURES, "alpha": args.alpha, "profile": args.profile,
               "mean": mu.tolist(), "std": sd.tolist(), "theta": model.theta().tolist()},
              open("models/linucb_final.json", "w"), indent=1)

    # ---- plots ----
    try:
        make_plots(out, summ, curves, rows, t, model, Xs, args)
    except ImportError:
        print("matplotlib not installed - skipping plots")
    print("\nresults written to", out)


def make_plots(out, summ, curves, alpha_rows, t, model, Xs, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in summ if n != "oracle"] + ["oracle"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    m = [summ[n]["reward"][0] for n in names]; s = [summ[n]["reward"][1] for n in names]
    colors = ["#d62728" if n == "LinUCB" else "#7f7f7f" if n != "oracle" else "#2ca02c" for n in names]
    ax[0].barh(names, m, xerr=s, color=colors); ax[0].invert_yaxis()
    ax[0].set_xlabel("mean reward on held-out questions"); ax[0].set_title(f"Policy comparison ({args.profile} rewards)")
    for n, c in (("LinUCB", "#d62728"), ("threshold rule (tuned)", "#1f77b4"), ("best fixed (tuned)", "#7f7f7f"), ("always k3", "#ff7f0e")):
        ax[1].scatter(summ[n]["hallucination_rate"][0], summ[n]["correct_rate_answerable"][0], s=90, color=c, label=n)
    ax[1].set_xlabel("hallucination rate (answers to unanswerable questions)"); ax[1].set_ylabel("correct rate on answerable questions")
    ax[1].set_title("Helpfulness vs. safety"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "policy_comparison.png", dpi=150); plt.close()

    plt.figure(figsize=(6.5, 4.2))
    for name, c in curves.items():
        plt.plot(c, label=name)
    plt.xlabel("questions seen by the learner"); plt.ylabel("cumulative regret (lower is better)")
    plt.title("Learning curve"); plt.legend(); plt.tight_layout(); plt.savefig(out / "learning_curve.png", dpi=150); plt.close()

    plt.figure(figsize=(5.5, 3.8))
    plt.errorbar([a for a, _ in alpha_rows], [m for _, (m, _) in alpha_rows], yerr=[s for _, (_, s) in alpha_rows], marker="o")
    plt.xlabel("alpha (exploration strength)"); plt.ylabel("held-out reward"); plt.title("Sensitivity to alpha")
    plt.tight_layout(); plt.savefig(out / "alpha_sensitivity.png", dpi=150); plt.close()

    acts = np.array([model.choose(x, explore=False) for x in Xs])
    conf = t["X"][:, CONF]; edges = np.quantile(conf, np.linspace(0, 1, 6)); b = np.clip(np.digitize(conf, edges[1:-1]), 0, 4)
    share = np.array([[np.mean(acts[b == q] == a) for a in range(4)] for q in range(5)])
    plt.figure(figsize=(6.5, 4))
    bottom = np.zeros(5)
    for a, name in enumerate(ACTIONS):
        plt.bar(range(5), share[:, a], bottom=bottom, label=name); bottom += share[:, a]
    plt.xticks(range(5), ["lowest 20%", "", "middle", "", "highest 20%"]); plt.xlabel("top-1 retrieval similarity")
    plt.ylabel("share of questions"); plt.title("What the learned policy does"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "action_by_confidence.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
