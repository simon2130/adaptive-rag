"""Step 3 (exploratory analysis): is LinUCB's gap to the tuned threshold rule real, and why does it exist?

    python src/extra_analysis.py

1. Paired comparison: every question is held out once per seed; per-question out-of-fold rewards are compared and a
   bootstrap over QUESTIONS gives the confidence interval.
2. Variants (all evaluated on the same folds): LinUCB with fewer features / more passes / alpha chosen by an inner
   cross-validation, and a full-information ridge policy (separates "bandit feedback" from "the feature model").
3. Which features separate answerable from unanswerable questions (AUC).
Variants other than the original specification were chosen after seeing the first results, so they are exploratory.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bandit import ABSTAIN, run_stream, standardize, threshold_policy, tune_threshold   # noqa: E402
from features import FEATURES                                                            # noqa: E402
from run_experiments import CONF, folds, load_tables, reward_matrix                      # noqa: E402

COLS = {n: i for i, n in enumerate(FEATURES)}
DENSE = [COLS[n] for n in FEATURES if n.startswith("dense")]


def linucb_fit(cols, alpha=0.5, epochs=5):
    def fit_predict(Xtr, Rtr, Xte, rng):
        (A, B), _, _ = standardize(Xtr[:, cols], Xte[:, cols])
        order = np.concatenate([rng.permutation(len(A)) for _ in range(epochs)])
        model, _ = run_stream(Rtr, A, order, alpha)
        return np.array([model.choose(x, explore=False) for x in B])
    return fit_predict


def linucb_nested_alpha(cols, alphas=(0.1, 0.5, 1.0, 2.0, 4.0), epochs=5):
    """alpha chosen on the training questions only (3-fold inner cross-validation)."""
    def fit_predict(Xtr, Rtr, Xte, rng):
        inner = np.arange(len(Xtr)) % 3
        rng.shuffle(inner)
        best, best_a = -1e9, alphas[0]
        for al in alphas:
            vals = []
            for f in range(3):
                tr, va = np.where(inner != f)[0], np.where(inner == f)[0]
                pred = linucb_fit(cols, al, epochs)(Xtr[tr], Rtr[tr], Xtr[va], rng)
                vals.append(Rtr[va][np.arange(len(va)), pred].mean())
            if np.mean(vals) > best:
                best, best_a = np.mean(vals), al
        return linucb_fit(cols, best_a, epochs)(Xtr, Rtr, Xte, rng)
    return fit_predict


def linucb_binned(col, nbins=6, alpha=0.5, epochs=5):
    """Tabular contextual bandit: the top-1 similarity is cut into quantile bins (one-hot), so every action can
    learn a step-shaped reward curve instead of a straight line."""
    def fit_predict(Xtr, Rtr, Xte, rng):
        edges = np.quantile(Xtr[:, col], np.linspace(0, 1, nbins + 1)[1:-1])
        enc = lambda X: np.eye(nbins)[np.digitize(X[:, col], edges)]
        A, B = enc(Xtr), enc(Xte)
        order = np.concatenate([rng.permutation(len(A)) for _ in range(epochs)])
        model, _ = run_stream(Rtr, A, order, alpha)
        return np.array([model.choose(x, explore=False) for x in B])
    return fit_predict


def ridge_full_info(cols, lam=1.0):
    """Supervised ridge regression of every action's reward on the features (sees ALL rewards of the training set)."""
    def fit_predict(Xtr, Rtr, Xte, rng):
        (A, B), _, _ = standardize(Xtr[:, cols], Xte[:, cols])
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Rtr)
        return (B @ W).argmax(1)
    return fit_predict


def best_fixed_depth():
    def fit_predict(Xtr, Rtr, Xte, rng):
        return np.full(len(Xte), int(np.argmax(Rtr[:, :3].mean(0))))
    return fit_predict


def threshold_rule(cols=None):
    def fit_predict(Xtr, Rtr, Xte, rng):
        tau, a = tune_threshold(Rtr, Xtr[:, CONF])
        return threshold_policy(tau, a, CONF)(Xte)
    return fit_predict


def oof_rewards(t, R, methods, seeds, n_folds=5):
    """mean out-of-fold reward of every question (averaged over seeds) for every method, on identical folds."""
    out = {name: np.zeros((seeds, len(R))) for name in methods}
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        fold = folds(t["answerable"], n_folds, rng)
        for f in range(n_folds):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            for name, fn in methods.items():
                acts = fn(t["X"][tr], R[tr], t["X"][te], np.random.default_rng(seed * 100 + f))
                out[name][seed, te] = R[te, acts]
    return {k: v.mean(0) for k, v in out.items()}


def bootstrap_ci(diff, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
    return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def auc(score, positive):
    """probability that a random positive question has a higher score than a random negative one"""
    order = score.argsort(); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                     # average ranks for ties
        m = score == v
        ranks[m] = ranks[m].mean()
    n1, n0 = positive.sum(), (~positive).sum()
    return (ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    t = load_tables("data/questions.json", "results/features.csv", "results/outcomes.csv")
    R = reward_matrix(t, "balanced")
    seeds = 10
    methods = {
        "LinUCB, all 9 features (original spec)": linucb_fit(list(range(9))),
        "LinUCB, dense features only (4)": linucb_fit(DENSE),
        "LinUCB, top-1 similarity only (1)": linucb_fit([COLS["dense_top1"]]),
        "LinUCB, top-1 + gap (2)": linucb_fit([COLS["dense_top1"], COLS["dense_gap12"]]),
        "LinUCB, top-1 similarity in 6 bins (tabular)": linucb_binned(COLS["dense_top1"], 6),
        "LinUCB, top-1 similarity in 4 bins (tabular)": linucb_binned(COLS["dense_top1"], 4),
        "LinUCB, all features, 20 passes": linucb_fit(list(range(9)), epochs=20),
        "LinUCB, all features, alpha=2": linucb_fit(list(range(9)), alpha=2.0),
        "LinUCB, all features, alpha by inner CV": linucb_nested_alpha(list(range(9))),
        "ridge, all features (full information)": ridge_full_info(list(range(9))),
        "ridge, top-1 similarity only (full information)": ridge_full_info([COLS["dense_top1"]]),
        "best fixed depth (tuned)": best_fixed_depth(),
        "threshold rule (tuned, full information)": threshold_rule(),
    }
    res = oof_rewards(t, R, methods, seeds)
    base, thr = res["LinUCB, all 9 features (original spec)"], res["threshold rule (tuned, full information)"]
    rows = []
    print(f"{'method':50s}{'reward':>8s}  vs threshold rule: diff [95% CI over questions]")
    for name, r in res.items():
        d, lo, hi = bootstrap_ci(r - thr)
        rows.append([name, f"{r.mean():.4f}", f"{d:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}"])
        print(f"{name:50s}{r.mean():8.3f}  {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    with open("results/extra_analysis.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "reward", "diff_vs_threshold", "ci_low", "ci_high"]); w.writerows(rows)

    d, lo, hi = bootstrap_ci(base - res["best fixed depth (tuned)"])
    print(f"\nLinUCB (original spec) minus best fixed depth: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    with open("results/extra_analysis.csv", "a", newline="") as f:
        csv.writer(f).writerow(["PAIRED: LinUCB (original spec) minus best fixed depth", "", f"{d:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}"])

    print("\nAUC of each feature for 'answerable' vs 'unanswerable' (0.5 = no information):")
    ans = t["answerable"]
    with open("results/feature_auc.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["feature", "auc_answerable_vs_unanswerable"])
        for n in FEATURES:
            a = auc(t["X"][:, COLS[n]], ans)
            w.writerow([n, f"{a:.3f}"]); print(f"  {n:22s}{a:.3f}")


if __name__ == "__main__":
    main()
