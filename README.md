# Adaptive Retrieval Depth and Abstention with LinUCB

Follow-up to our first project (*Transformer-based question answering over software documentation*, FastAPI docs).
In the first project two decisions were fixed by hand: **how many chunks to give the language model (always 4)** and
**when to say "I don't know" (left to the prompt)**. Here a **LinUCB contextual bandit learns both decisions** from experience.

> Demo video: https://drive.google.com/file/d/1zDRHpfl1q0CpPOfN_aMOC7rE0lJswch7/view

## 1. Motivation (what the first project showed)

- Retrieval depth matters. With the top-1 chunk the dense retriever found the right page for 75% of questions, with the top-3 for 95.5% and with the top-5 for 97.7%. More chunks help recall but add noise, cost and latency.
- Abstention was weak. A keyword-search system answered a question about calling the API from another domain with a confident, wrong OAuth2 explanation instead of saying it did not know.

A fixed depth and a fixed prompt treat easy and hard questions the same way. A policy that looks at *how good the retrieval looks* can use few chunks when the evidence is clear, more when it is not, and refuse when nothing relevant was found.

## 2. Problem formulation

**One decision per question** (a contextual bandit, so there is no "next step" and the reward arrives immediately).

| Action | Meaning |
|---|---|
| `k1`, `k3`, `k5` | answer with the top 1, 3 or 5 retrieved chunks |
| `abstain` | answer "I don't know" without calling the generator |

**Context** (9 features computed from retrieval, before answering; `src/features.py`): top-1 dense similarity, gap between the 1st and 2nd score, mean of the top-5 scores, gap between the 1st and 5th, BM25 top-1 score per question word, BM25 score gap, whether BM25 and the dense retriever agree on the top page, share of the top-5 chunks that come from the top-1 page, and question length.

**Reward** (`src/rewards.py`, profile `balanced`):

| Outcome | Reward | Why |
|---|---|---|
| Correct answer to an answerable question | **+1.0** | what we want |
| Wrong answer to an answerable question | **-1.0** | misleading, worse than no answer |
| Any answer to an unanswerable question (hallucination) | **-2.0** | confidently inventing is the worst outcome |
| Abstaining on an unanswerable question | **+1.0** | the correct behaviour |
| Abstaining on an answerable question | **-0.3** | safe, but unhelpful |
| Each chunk given to the generator | **-0.03 per chunk** | context cost and latency: breaks ties between equally good depths |

If the generator itself says "I don't know" (also in the short forms "You don't know" / "Don't know"), the outcome is treated as an abstention (the chunk cost is still paid).
Two more profiles test how much the result depends on these numbers: `cautious` (wrong answers cost -2, hallucinations -3) and `eager` (wrong answers cost only -0.5, abstaining on an answerable question -0.6).

## 3. Method

**LinUCB** (disjoint version): for each action *a* it keeps a ridge-regression model of the expected reward given the standardized context *x*, with `A_a = I + sum x x^T` and `b_a = sum r x`. It chooses `argmax_a  theta_a . x + alpha * sqrt(x^T A_a^-1 x)` with `theta_a = A_a^-1 b_a`: the estimate plus an uncertainty bonus, so rarely tried actions are explored. It only observes the reward of the action it chose (bandit feedback). We use `alpha = 0.5` (sensitivity analysis included) and 5 passes over a shuffled training stream.

**Why LinUCB and not Q-learning.** Each question needs one decision and its reward is immediate, which is exactly a contextual bandit. Q-learning is for sequential decisions with changing states (for example "retrieve more, look again, then decide"), which would need a hand-designed multi-step environment and many more training episodes than our few hundred questions provide. We therefore treat Q-learning as future work.

**Baselines** (all evaluated on the same held-out questions):
- *always k1 / k3 / k5* and *always abstain*;
- *best fixed* depth, tuned on the training questions;
- *threshold rule (tuned)*: "abstain if the top-1 similarity is below a threshold, otherwise answer with a fixed depth", with the threshold and depth tuned on the training set using **full information** (a strong baseline: LinUCB only gets bandit feedback);
- *random*, and an *oracle* that picks the best action for every question (upper bound).

## 4. Data

`data/questions.json`: **232 questions** written from the FastAPI documentation (pinned commit `05e6df7`), each checked automatically against the docs.

| Category | Questions | Description |
|---|---|---|
| answerable | 142 | has a gold documentation page and `key_terms` (96 different pages covered); 44 come from the first project |
| off-topic | 28 | general knowledge, nothing to do with software |
| other-technology | 30 | questions about other frameworks and tools (Django, Spring, React, ...) |
| hard-negative | 32 | plausible FastAPI-style questions that the documentation does not answer (rate limiting, Kafka, Stripe, ...) |

39% of the questions are unanswerable, so the learner has to learn abstention from many examples. For every unanswerable question a script verified that its distinctive terms occur nowhere in the documentation.

**Automatic correctness.** An answer to an answerable question is *correct* if it is not a refusal and contains at least half of the question's `key_terms` (terms may list alternatives, e.g. `"POST|create"`). No human grading is needed, which makes the reward consistent and repeatable, but it is a proxy (see limitations).

## 5. Pipeline

1. `src/ingest.py` chunks the docs (same as the first project).
2. `src/build_outcomes.py` computes the features of every question and runs the language model (Qwen2.5-3B-Instruct, dense retriever) once for every question and every depth k, storing correctness and refusals in `results/outcomes.csv`. This table is built once (about 700 generations, resumable).
3. `src/run_experiments.py` learns and evaluates policies **on the stored table**, which takes seconds: 5-fold cross-validation (the learner never sees the questions it is tested on) repeated over 10 random seeds, plus sensitivity analyses over `alpha` and the reward profile, and a final model for the demo. `src/extra_analysis.py` adds paired comparisons with bootstrap intervals over questions, learner variants and the feature analysis of section 8.4.
4. `src/extra_analysis.py` runs the exploratory analysis of section 8.4 (paired comparison, feature variants, feature AUC).
5. `app.py` demo: for a new question it computes the features, lets the policy pick the action and then answers (or abstains).

`python src/build_outcomes.py --proxy` is a fast debugging mode (BM25 only, no model) used to test the pipeline; its numbers are not reported.

**Metrics** (held-out questions): mean reward; correct rate on answerable questions; answer precision (correct answers among the answers given); hallucination rate (unanswerable questions that were answered); missed rate (answerable questions not answered); average number of chunks used.

## 6. Repository structure

```
app.py                         demo UI
adaptive_rag_notebook.ipynb    Colab notebook that runs everything
requirements.txt
data/questions.json            232 questions with gold pages and key terms
src/ingest.py retrieve.py rag.py      retrieval and generation (from the first project)
src/rewards.py                 reward profiles, refusal detection, key-term scoring
src/features.py                context features
src/build_outcomes.py          step 1: outcome table
src/bandit.py                  LinUCB, baselines, metrics
src/run_experiments.py         step 2: cross-validated comparison, sensitivity, plots, final model
src/extra_analysis.py          step 3: paired comparisons, learner variants, feature AUC (exploratory)
src/rescore_outcomes.py        rescores stored answers after a change of the refusal detector (no model needed)
src/extra_analysis.py          step 3: paired comparison and variants (exploratory)
results/                       outcome table, comparison tables and plots
models/linucb_final.json       learned policy used by the demo
```

## 7. How to run

**Google Colab (recommended):** upload `adaptive_rag_notebook.ipynb`, choose a T4 GPU and run the cells in order. Results are saved to `MyDrive/adaptive-rag`.

**Local machine:**
```bash
pip install -r requirements.txt
mkdir -p data/fastapi && cd data/fastapi && git init -q && git remote add origin https://github.com/fastapi/fastapi \
  && git fetch -q --depth 1 origin 05e6df7e906c3decba377c37548019973f40bf15 && git checkout -q FETCH_HEAD && cd ../..
python src/ingest.py
python src/build_outcomes.py        # GPU recommended
python src/run_experiments.py
python app.py
```

## 8. Results

All numbers are on **held-out questions** (5-fold cross-validation repeated over 10 random seeds; `results/`). Rewards use the `balanced` profile unless stated. The 232 questions: 142 answerable, 90 unanswerable.

### 8.1 Policy comparison

| Policy | Reward (mean ± std over runs) | Correct, answerable | Answer precision | Hallucination rate | Missed rate | Avg chunks |
|---|---|---|---|---|---|---|
| oracle | 0.932 ± 0.03 | 0.94 | 1.00 | 0.000 | 0.056 | 0.78 |
| threshold rule (tuned) | 0.709 ± 0.09 | 0.78 | 0.86 | 0.021 | 0.106 | 1.27 |
| always k1 | 0.683 ± 0.11 | 0.81 | 0.84 | 0.078 | 0.085 | 1.00 |
| always k3 | 0.674 ± 0.09 | 0.85 | 0.85 | 0.056 | 0.042 | 3.00 |
| LinUCB | 0.671 ± 0.10 | 0.79 | 0.86 | 0.049 | 0.113 | 1.98 |
| best fixed (tuned) | 0.638 ± 0.10 | 0.81 | 0.82 | 0.089 | 0.064 | 1.84 |
| always k5 | 0.588 ± 0.10 | 0.87 | 0.84 | 0.100 | 0.021 | 5.00 |
| random | 0.520 ± 0.11 | 0.62 | 0.83 | 0.064 | 0.296 | 2.21 |
| always abstain | 0.204 ± 0.01 | 0.00 | 0.00 | 0.000 | 1.000 | 0.00 |

*always k1/k3/k5 are fixed policies chosen in advance (the best of them in hindsight is always k1). "best fixed (tuned)" picks the depth on the training questions of each fold, like the other learned or tuned policies.*

![Policy comparison](results/policy_comparison.png)

- **The tuned threshold rule is the best policy** (reward 0.709): "abstain if the top-1 similarity is below a threshold, otherwise answer with a fixed depth". It beats LinUCB by 0.049 (paired difference over questions with a 95% bootstrap interval: -0.049 [-0.090, -0.010]) and the tuned fixed depth by +0.080 [+0.024, +0.143]. It looks at a single feature and is tuned with full information about the training rewards, whereas LinUCB only sees the reward of the action it chose.
- **LinUCB is not reliably better than a fixed depth.** Its reward (0.671) is within noise of always using one chunk (0.683) or three (0.674); against the tuned fixed depth the paired difference is +0.031 [-0.021, +0.087], which includes zero.
- **The safety benefit is small.** LinUCB answers an unanswerable question in 4.9% of cases against 5.6-10.0% for the fixed depths (the threshold rule: 2.1%), but it uses 2.0 chunks on average, more than the threshold rule (1.3).
- The oracle (best action for every question, using hindsight) reaches 0.932. This headroom cannot be reached from retrieval signals alone.

### 8.2 What the learned policy does

| Question category | k1 | k3 | k5 | abstain |
|---|---|---|---|---|
| answerable | 0.27 | 0.40 | 0.26 | **0.07** |
| off-topic | 0.06 | 0.05 | 0.03 | **0.86** |
| other-technology | 0.11 | 0.13 | 0.04 | **0.72** |
| hard-negative | 0.15 | 0.17 | 0.07 | **0.61** |

![Actions by retrieval confidence](results/action_by_confidence.png)

LinUCB abstains on 86% of off-topic questions, 72% of other-technology questions and 61% of hard negatives, answers 93% of answerable questions, and mostly picks three chunks for them.

### 8.3 Sensitivity to the reward numbers

| Reward profile | LinUCB | threshold rule | always k1 | always k3 | best fixed (tuned) |
|---|---|---|---|---|---|
| balanced | 0.666 | 0.705 | 0.683 | 0.674 | 0.640 |
| cautious | 0.575 | 0.634 | 0.593 | 0.587 | 0.533 |
| eager | 0.545 | 0.552 | 0.551 | 0.539 | 0.529 |

The threshold rule is ahead of LinUCB under all three reward profiles. Under the `eager` profile (wrong answers are cheap) all policies except random and always-abstain are close together. The ranking of the two main approaches does not depend on the exact reward numbers.

### 8.4 Why is a one-feature rule as good as the learner? (exploratory)

Which retrieval signals tell answerable from unanswerable questions (AUC: 0.5 = no information, 1.0 = perfect)?

| Feature | AUC |
|---|---|
| dense_top1 | 0.985 |
| dense_mean5 | 0.983 |
| bm25_top1_per_token | 0.852 |
| dense_gap15 | 0.794 |
| agree_top1 | 0.728 |
| page_concentration | 0.694 |
| query_len | 0.634 |
| dense_gap12 | 0.629 |
| bm25_gap_ratio | 0.553 |

**The top-1 similarity (and the mean of the top-5) separates answerable from unanswerable questions almost perfectly (AUC 0.985).** Most of the other features add little. We then tried variants of the learner. These were chosen *after* seeing the first results, so they are exploratory; the main result above uses the original specification.

| Method (same folds, 10 seeds x 5 folds) | Reward | Difference to threshold rule [95% CI] |
|---|---|---|
| LinUCB, all 9 features (original spec) | 0.672 | -0.049 [-0.090, -0.010] |
| LinUCB, dense features only (4) | 0.680 | -0.042 [-0.076, -0.008] |
| LinUCB, top-1 similarity only (1) | 0.696 | -0.026 [-0.062, +0.011] |
| LinUCB, top-1 + gap (2) | 0.686 | -0.036 [-0.074, -0.000] |
| LinUCB, top-1 similarity in 6 bins (tabular) | 0.664 | -0.058 [-0.115, -0.007] |
| LinUCB, top-1 similarity in 4 bins (tabular) | 0.661 | -0.060 [-0.120, -0.007] |
| LinUCB, all features, 20 passes | 0.672 | -0.050 [-0.091, -0.011] |
| LinUCB, all features, alpha=2 | 0.666 | -0.056 [-0.106, -0.009] |
| LinUCB, all features, alpha by inner CV | 0.643 | -0.079 [-0.128, -0.034] |
| ridge, all features (full information) | 0.648 | -0.074 [-0.137, -0.017] |
| ridge, top-1 similarity only (full information) | 0.658 | -0.064 [-0.124, -0.013] |
| best fixed depth (tuned) | 0.641 | -0.080 [-0.143, -0.024] |
| threshold rule (tuned, full information) | 0.722 | - |

- **Fewer features help.** With only the top-1 similarity LinUCB reaches 0.696, and its gap to the threshold rule is no longer distinguishable from zero. With 9 features and about 185 training questions per fold the model is too flexible.
- **It is not under-trained and alpha is not the problem.** 20 passes over the data, a larger alpha, or alpha chosen by inner cross-validation do not improve it.
- **Bandit feedback is not the main handicap.** A supervised ridge model that sees all rewards of the training questions is no better with 9 features (0.648) than LinUCB (0.672).
- **Binning the similarity did not help** (0.664 and 0.661): with this little data every bin-action pair is learned from very few examples.

### 8.5 Learning curve and exploration

![Learning curve](results/learning_curve.png)
![Alpha sensitivity](results/alpha_sensitivity.png)

Held-out reward for different alpha (alpha=0.0: 0.641, alpha=0.1: 0.661, alpha=0.3: 0.656, alpha=0.5: 0.666, alpha=1.0: 0.667, alpha=2.0: 0.657) varies by less than the spread between runs (about 0.1), so we report no reliable effect of alpha.

### 8.6 What the outcome table shows about the generator and the scoring

- **The generator already refuses almost all unanswerable questions by itself:** 249 of the 270 outcomes (92%); off-topic 96%, other technologies 96%, hard negatives 85%. This is why the learned abstain action has little left to improve: only 21 outcomes are real hallucinations.
- **Depth helps a little, and the generator limits the rest:** on answerable questions the share of correct answers is 0.81 / 0.85 / 0.87 for k = 1 / 3 / 5, while the right documentation page is among the retrieved chunks in 78% / 94% / 98% of cases. With a small chunk cost, extra depth rarely pays for itself.
- **Scoring by key terms has some false negatives.** In 36 of the 426 answerable outcomes the right page was retrieved, the model did not refuse, and the answer was still counted wrong.
- **A bug in our scoring changed the conclusions, and we fixed it.** The first version of the refusal detector only recognised phrases like "I don't know". The 3B model often answers an unanswerable question with just "You don't know" or "Don't know". 32 of the 54 unanswerable outcomes that were counted as hallucinations were in fact such refusals. With the first detector the fixed depths seemed to hallucinate in 17-23% of cases and LinUCB looked clearly better than them; with the corrected detector the fixed depths hallucinate in 6-10% of cases and the advantage disappears. The detector is now in `src/rewards.py`, and `src/rescore_outcomes.py` rescored the stored answers without calling the model again. The lesson: validate automatic scoring by reading the cases it labels.

### 8.7 Conclusion

A learned depth and abstention policy is feasible and behaves sensibly: it abstains where retrieval is weak and answers where it is strong. But in our experiment it **did not improve on simple baselines**: LinUCB is statistically indistinguishable from a tuned fixed depth, and a one-parameter threshold on the top-1 similarity is better than both. Three things explain this: the generator already refuses most out-of-scope questions, the depth decision matters little (the correct-answer rate rises only about 6 points from one to five chunks), and one retrieval feature already carries almost all of the abstention signal while the data set is small. The learner comes close once it is restricted to that feature.

## 9. Limitations

- Correctness is judged automatically from key terms, which can mark a correct answer wrong (a paraphrase without the term) or a wrong one correct. It is consistent and repeatable, but it is a proxy for human judgment.
- Refusals are detected with text patterns. The first version of the detector missed short refusals (section 8.6); the current one can still misjudge hedged answers (for example a wrong guess that begins with "the context does not specify") in either direction.
- The outcome table covers 232 questions from one library's documentation, one generator model and one dense retriever; a different model or corpus would need a new table.
- LinUCB assumes the expected reward is linear in the features, and treats questions as independent.
- With 232 questions the comparisons between policies have wide uncertainty (section 8.1); the learner variants of section 8.4 were chosen after seeing the first results and are exploratory. The comparison with the threshold rule is exploratory beyond the original specification (section 8.4).
- The 232 questions are few; the abstention signal turned out to be one dominant feature, so a richer feature set or a larger dataset might change the ranking.
- Only three depths and one abstain action are available; Q-learning with multi-step retrieval is future work.

## 8. Team members

| Name | ID |
|---|---|
| Biniyam Girma | ATE/7146/14 |
| Estifanos Yitayew | ATE/9512/14 |
| Simon Mesfin | ATE/7211/14 |
| Yared Kiros  | ATE/7702/14 |
| Yeabsira Addis | ATE/8574/14 |
| Yosef Ashebir | ATE/4638/14 |
