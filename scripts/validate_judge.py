"""Check the LLM judge against FinanceBench's human labels.

Usage: python scripts/validate_judge.py tune   (answers to dev questions: for adjusting the judge)
       python scripts/validate_judge.py eval   (answers to test questions: the reported agreement)
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from filing_qa.data import load_config
from filing_qa.grading import judge, parse_gold

LABELS = {"Correct Answer": "correct", "Incorrect Answer": "incorrect", "Refusal": "refused"}
N_PER_LABEL = {"tune": 15, "eval": 50}

which = sys.argv[1]
cfg = load_config()
split = json.loads(Path(cfg["paths"]["split"]).read_text())
ids = set(split["dev"] if which == "tune" else split["test"])

files = sorted(Path(cfg["paths"]["financebench"], "results").glob("*.jsonl"))
human = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
human = human[human["label"].isin(LABELS) & human["financebench_id"].isin(ids)].copy()
human["human"] = human["label"].map(LABELS)
print(f"{len(human)} labelled answers available:", human["human"].value_counts().to_dict())

# Equal numbers of each label, so easy refusals don't inflate agreement.
n = N_PER_LABEL[which]
sample = pd.concat([g.sample(min(len(g), n), random_state=cfg["seed"]) for _, g in human.groupby("human")])

rows = []
for i, r in enumerate(sample.itertuples(), start=1):
    verdict, reasoning = judge(cfg, r.question, r.gold_answer, str(r.model_answer),
                               trace_file=f"judge_validation_{which}.jsonl",
                               trace_info={"financebench_id": r.financebench_id,
                                           "source": f"{r.model_name}_{r.eval_mode}"})
    rows.append({"financebench_id": r.financebench_id, "source": f"{r.model_name}_{r.eval_mode}",
                 "text_gold": parse_gold(r.gold_answer) is None,
                 "human": r.human, "judge": verdict, "reasoning": reasoning})
    print(f"[{i}/{len(sample)}] human={r.human:9} judge={verdict}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"results/judge_validation_{which}.csv", index=False)

print(f"\nn={len(res)}  agreement={(res['human'] == res['judge']).mean():.3f}  "
      f"kappa={cohen_kappa_score(res['human'], res['judge']):.3f}")
print(pd.crosstab(res["human"], res["judge"], rownames=["human"], colnames=["judge"]))
for text_gold, g in res.groupby("text_gold"):
    kind = "text gold" if text_gold else "numeric gold"
    print(f"{kind}: n={len(g)}, agreement={(g['human'] == g['judge']).mean():.3f}")