"""Why does personal history help defection ranking but not overall accuracy?

Works on the per-row test predictions from run_models.py, restricted to D/R members on roll calls
with a party majority (the rows where "defection" is defined). Party majority is used here only to
score predictions, never as a model input.

1. Error decomposition. A cell = one party on one roll call. A model's direction for a cell is the
   majority of its predictions for that party's members. Every error is exactly one of:
     E1 direction error      loyal member, model predicted against the party, and the model got the
                             party's direction wrong for the whole cell
     E2 missed defection     member defected, model predicted the party majority
     E3 false individual     loyal member flagged as defecting while the model got the direction right
   so accuracy = 1 - E1 - E2 - E3.
2. Defection ranking. Score = P(vote != party majority). Pooled AUC mixes "which roll calls produce
   defections" with "which members defect"; within-cell AUC compares only defectors and loyalists in
   the same party on the same roll call. Context-only models give every member of a cell the same
   score, so their within-cell AUC is exactly 0.5.
"""
import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True)
ap.add_argument("--out", required=True, help="prefix for output CSVs")
ap.add_argument("--extra", help="second predictions file (e.g. --tiers Ar Br run) merged on row keys")
a = ap.parse_args()

d = pd.read_parquet(a.preds)
if a.extra:
    e = pd.read_parquet(a.extra)
    new = [c for c in e.columns if c.startswith("p_") and c not in d.columns]
    d = d.merge(e[["congress", "rollnumber", "icpsr"] + new], on=["congress", "rollnumber", "icpsr"], how="left")
d = d[d.defect.notna()].copy()
d["pm"], d["dft"] = d.pm_vote.astype(int), d.defect.astype(int)
d["party"] = d.party.astype(str)
CELL = ["congress", "rollnumber", "party"]
NAMES = {"B1": "B1 party-only rule", "A": "A context only", "B": "B context + history",
         "Ar": "Ar context, no raw party", "Br": "Br Ar + relative history"}
MODELS = {k: v for k, v in NAMES.items() if "p_" + k in d.columns}
HIST = [k for k in ("B", "Br") if k in MODELS]                  # models that can separate members of a cell

def decompose(x, k):
    yh = (x["p_" + k] >= 0.5).astype(int)
    direction = (yh.groupby([x[c] for c in CELL]).transform("mean") >= 0.5).astype(int)
    loyal, against, dir_ok = x.dft == 0, yh != x.pm, direction == x.pm
    r = {"acc": (yh == x.y).mean(), "direction_acc": dir_ok.mean(), "defect_rate": x.dft.mean(),
         "E1_direction_err": (loyal & against & ~dir_ok).mean(),
         "E2_missed_defection": (~loyal & ~against).mean(),
         "E3_false_individual": (loyal & against & dir_ok).mean(),
         "hit_via_wrong_direction": (~loyal & against & ~dir_ok).mean(),
         "hit_individual": (~loyal & against & dir_ok).mean()}
    assert abs(r["acc"] - (1 - r["E1_direction_err"] - r["E2_missed_defection"] - r["E3_false_individual"])) < 1e-9
    return r

def within_cell_auc(x, s):
    """Pair-weighted AUC over (defector, loyalist) pairs from the same party on the same roll call."""
    x = x.assign(s=s)
    g = x.groupby(CELL)
    nd, n = g.dft.transform("sum"), g.dft.transform("size")
    x = x[(nd > 0) & (nd < n)]
    x = x.assign(r=x.groupby(CELL).s.rank(method="average"))
    c = x.groupby(CELL).agg(nd=("dft", "sum"), n=("dft", "size"))
    c["U"] = x[x.dft == 1].groupby(CELL).r.sum() - c.nd * (c.nd + 1) / 2
    return c.U.sum() / (c.nd * (c.n - c.nd)).sum(), len(c)

def ranking(x, k):
    p = x["p_" + k].values
    s = np.where(x.pm.values == 1, 1 - p, p)                     # P(vote != party majority)
    order = np.argsort(-s, kind="stable")
    top = lambda q: x.dft.values[order[: max(1, int(q * len(x)))]].mean()
    w, ncell = within_cell_auc(x, s)
    dft = x.dft.values == 1
    return {"defect_auc_pooled": roc_auc_score(dft, s), "defect_auc_within_cell": w, "cells_with_defection": ncell,
            "base_defect_rate": dft.mean(), "precision_top1pct": top(0.01), "precision_top5pct": top(0.05),
            "defectors_scored_over_0.5": (s[dft] > 0.5).mean(),
            "median_score_defectors": np.median(s[dft]), "median_score_loyal": np.median(s[~dft])}

folds = [(str(c), d[d.congress == c]) for c in sorted(d.congress.unique())] + [("all", d)]
dec = pd.DataFrame([{"test_congress": f, "model": MODELS[k], **decompose(x, k)} for f, x in folds for k in MODELS])
rank = pd.DataFrame([{"test_congress": f, "model": MODELS[k], **ranking(x, k)} for f, x in folds for k in MODELS])

# where does history change things? loyalty bucket from the PREVIOUS congress (a pre-vote quantity)
bins = pd.cut(d.prev_party_loyalty, [0, 0.8, 0.9, 0.95, 1.0001], right=False,
              labels=["<0.80", "0.80-0.90", "0.90-0.95", ">=0.95"]).astype(str)
d["loyalty_bucket"] = np.where(d.prev_party_loyalty.isna(), "no prior congress", bins)
d["vote_type"] = d.vote_question.astype(str)
top_types = d.vote_type.value_counts().index[:6]
def by(col, keep=None):
    rows = []
    for v, x in d.groupby(col):
        if keep is not None and v not in keep:
            continue
        r = {col: v, "rows": len(x), "defect_rate": x.dft.mean()}
        r.update({f"acc_{k}": ((x["p_" + k] >= 0.5) == x.y).mean() for k in MODELS})
        for k in HIST:
            p = x["p_" + k].values
            r[f"within_cell_auc_{k}"] = within_cell_auc(x, np.where(x.pm.values == 1, 1 - p, p))[0]
        rows.append(r)
    return pd.DataFrame(rows)
loy, vt = by("loyalty_bucket"), by("vote_type", set(top_types))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for name, t in [("decomposition", dec), ("ranking", rank), ("by_loyalty", loy), ("by_votetype", vt)]:
    t.to_csv(f"{a.out}_{name}.csv", index=False)
    print(f"\n--- {name}"); print(t.round(3).to_string(index=False))
