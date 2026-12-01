"""Rewrite the `refused` and `correct` columns of results/outcomes.csv from the stored answer text with the current
refusal detector (src/rewards.py). Run it after changing the detector; no language model is needed."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rewards import is_correct, is_refusal   # noqa: E402

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/outcomes.csv")
qs = {q["id"]: q for q in json.load(open("data/questions.json", encoding="utf-8"))}
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
changed = 0
for r in rows:
    ref = is_refusal(r["answer"])
    cor = is_correct(qs[int(r["id"])]["answerable"], ref, float(r["coverage"]))
    changed += (int(ref) != int(r["refused"])) or (int(cor) != int(r["correct"]))
    r["refused"], r["correct"] = int(ref), int(cor)
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} outcomes rescored, {changed} changed")
