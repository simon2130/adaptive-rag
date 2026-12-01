"""Reward design for the depth / abstention decision.

Actions (arms): answer using the top-1, top-3 or top-5 chunks, or abstain ("I don't know").
The reward of one (question, action) pair is computed from a stored outcome, so the reward profile can be changed
and the learner re-run without calling the language model again.
"""
import re

KS = (1, 3, 5)
ACTIONS = ["k1", "k3", "k5", "abstain"]          # column order everywhere
ABSTAIN = 3

PROFILES = {
    # A wrong answer costs more than a missing answer; inventing an answer to an out-of-scope question costs most.
    "balanced": dict(correct=1.0, wrong=-1.0, hallucination=-2.0, abstain_ok=1.0, abstain_miss=-0.3, chunk_cost=0.03),
    # Safety first: wrong answers are very costly.
    "cautious": dict(correct=1.0, wrong=-2.0, hallucination=-3.0, abstain_ok=1.0, abstain_miss=-0.2, chunk_cost=0.03),
    # Helpfulness first: wrong answers are tolerated, abstaining on answerable questions is costly.
    "eager":    dict(correct=1.0, wrong=-0.5, hallucination=-1.0, abstain_ok=0.5, abstain_miss=-0.6, chunk_cost=0.03),
}

_REFUSAL = re.compile(
    r"(i (do not|don't|dont) know|cannot answer|can't answer|can not answer|unable to answer|"
    r"(does|do) not (contain|mention|provide|include|cover|discuss)|(is|are) not (mentioned|covered|discussed|available|found) in|"
    r"not (mentioned|covered|discussed) in the (provided )?context|no (relevant )?information (is )?(available|provided|found)|"
    r"(context|documentation) (does not|doesn't|doesn’t))", re.I)


_STARTS_WITH_DONT_KNOW = re.compile(r"^\W*((i|you|we)\s+)?(do not|don'?t|dont)\s+know\b", re.I)


def is_refusal(text):
    """True when the model says it cannot answer. Deliberately stricter than the first project's detector, which also
    fired on correct answers containing the words 'not provided'. It also recognises the short forms the 3B model
    uses ("You don't know", "Don't know") and empty answers that contain nothing but a source list."""
    t = (text or "").strip()
    if not t:
        return True
    if _STARTS_WITH_DONT_KNOW.search(t):
        return True
    if len(re.sub(r"sources?:.*$", "", t, flags=re.I | re.S).strip()) < 15:
        return True
    return bool(_REFUSAL.search(t))


def key_coverage(answer, key_terms):
    """Share of key terms present in the answer. A term may list alternatives separated by '|'."""
    a = (answer or "").lower()
    if not key_terms:
        return 0.0
    hit = [any(alt.strip().lower() in a for alt in term.split("|")) for term in key_terms]
    return sum(hit) / len(hit)


def is_correct(answerable, refused, coverage, threshold=0.5):
    return bool(answerable and not refused and coverage >= threshold)


def reward(profile, answerable, action, correct, refused):
    """Reward of one action on one question. action: 0..2 = answer with KS[action] chunks, 3 = abstain."""
    p = PROFILES[profile] if isinstance(profile, str) else profile
    if action == ABSTAIN or refused:
        r = p["abstain_ok"] if not answerable else p["abstain_miss"]
    elif answerable:
        r = p["correct"] if correct else p["wrong"]
    else:
        r = p["hallucination"]
    if action != ABSTAIN:
        r -= p["chunk_cost"] * KS[action]
    return r
