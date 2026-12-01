"""LinUCB (disjoint, one linear model per action) and the policies it is compared with."""
import numpy as np

from rewards import ABSTAIN, ACTIONS, KS


class LinUCB:
    """Contextual bandit. For each action a we keep A_a = I + sum x x^T and b_a = sum r x.
    Estimated reward  theta_a . x  with theta_a = A_a^-1 b_a;  choose the action maximising
    theta_a . x + alpha * sqrt(x^T A_a^-1 x)  (estimate + uncertainty bonus)."""

    def __init__(self, n_actions, dim, alpha=0.5):
        self.alpha = alpha
        self.A = np.array([np.eye(dim) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, dim))

    def scores(self, x, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        out = np.empty(len(self.A))
        for a in range(len(self.A)):
            inv_x = np.linalg.solve(self.A[a], x)
            theta_x = self.b[a] @ inv_x                      # theta_a . x  =  b^T A^-1 x
            out[a] = theta_x + alpha * np.sqrt(max(x @ inv_x, 0.0))
        return out

    def choose(self, x, explore=True):
        return int(np.argmax(self.scores(x, None if explore else 0.0)))

    def update(self, a, x, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x

    def theta(self):
        return np.array([np.linalg.solve(self.A[a], self.b[a]) for a in range(len(self.A))])


def standardize(X_train, X_other=None):
    mu, sd = X_train.mean(0), X_train.std(0)
    sd[sd < 1e-9] = 1.0
    f = lambda X: np.hstack([(X - mu) / sd, np.ones((len(X), 1))])      # last column = bias
    return (f(X_train), None if X_other is None else f(X_other)), mu, sd


def run_stream(R, Xs, order, alpha, rng=None):
    """Online learning with bandit feedback: the learner only sees the reward of the action it chose.
    Returns the trained model and per-step regret against the best action for that question."""
    model = LinUCB(R.shape[1], Xs.shape[1], alpha)
    regret = np.empty(len(order))
    for t, i in enumerate(order):
        a = model.choose(Xs[i])
        model.update(a, Xs[i], R[i, a])
        regret[t] = R[i].max() - R[i, a]
    return model, regret


# ---------------- policies (return one action per row) ----------------
def fixed_policy(a):
    return lambda X: np.full(len(X), a)


def random_policy(rng):
    return lambda X: rng.integers(0, len(ACTIONS), len(X))


def tune_threshold(R_train, conf_train):
    """Best rule 'abstain if confidence < tau, else answer with fixed depth', tuned with FULL information on the
    training set (a strong baseline: the learner only gets bandit feedback)."""
    best = (-1e9, None, None)
    for tau in np.unique(np.quantile(conf_train, np.linspace(0, 1, 41))):
        for a in range(len(KS)):
            acts = np.where(conf_train < tau, ABSTAIN, a)
            val = R_train[np.arange(len(acts)), acts].mean()
            if val > best[0]:
                best = (val, tau, a)
    return best[1], best[2]


def threshold_policy(tau, a, conf_idx):
    return lambda X: np.where(X[:, conf_idx] < tau, ABSTAIN, a)


def best_fixed(R_train):
    return int(np.argmax(R_train.mean(0)))


# ---------------- evaluation ----------------
def evaluate(actions, idx, R, tables):
    """Metrics of a policy on the questions `idx` (actions[j] is the action taken on question idx[j])."""
    idx = np.asarray(idx); actions = np.asarray(actions)
    ans = tables["answerable"][idx]
    refused = tables["refused"][idx, actions]
    correct = tables["correct"][idx, actions]
    answered = (actions != ABSTAIN) & (refused == 0)
    n_ans, n_un = max(ans.sum(), 1), max((~ans).sum(), 1)
    return {
        "reward": R[idx, actions].mean(),
        "correct_rate_answerable": correct[ans].sum() / n_ans,                 # helpfulness
        "answer_precision": correct.sum() / max(answered.sum(), 1),            # of the answers given, how many are right
        "hallucination_rate": answered[~ans].sum() / n_un,                     # answered an out-of-scope question
        "missed_rate": (~answered[ans]).sum() / n_ans,                         # abstained / refused an answerable question
        "avg_chunks": np.where(actions == ABSTAIN, 0, np.array(KS + (0,))[actions]).mean(),
    }
