"""Run from project root. All model inputs and category counts precede the test Congress."""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
if __package__:
    from .compare_personal_history import CONTEXT, HISTORY, KEY, RESULTS, REPLICATES
else:
    from compare_personal_history import CONTEXT, HISTORY, KEY, RESULTS, REPLICATES

WINDOWS = {"recent": 114, "expanded": 103}
CATEGORIES = ["vote_question", "party", "bill_type"]


def train(chamber, *, tests=(116, 117, 118), windows=None, root=None):
    from pathlib import Path
    root = Path(".") if root is None else Path(root)
    windows = WINDOWS if windows is None else windows
    columns = KEY + ["y", "defect"] + CONTEXT + HISTORY
    data = pd.read_parquet(root / f"data/processed/expanded_{chamber}.parquet", columns=columns,
                           filters=[("congress", ">=", min(windows.values())), ("congress", "<=", max(tests))])
    for col in CATEGORIES:
        data[col] = data[col].astype("category")
    data = data.sort_values(KEY, ignore_index=True)
    assert not data.duplicated(KEY).any()
    for congress in tests:
        test = data.loc[data.congress.eq(congress)]
        pred = test[KEY + ["y", "defect"]].copy()
        for window, start in windows.items():
            tr = data.loc[data.congress.between(start, congress - 1)]
            x = tr[CONTEXT + HISTORY].copy()
            xt = test[CONTEXT + HISTORY].copy()
            for col in CATEGORIES:
                counts = x[col].value_counts()
                levels = counts[counts > 0].index.tolist()
                # Histogram boosting supports at most 255 nonmissing levels.
                if len(levels) > 255:
                    keep = levels[:254]
                    levels = keep + ["__OTHER__"]
                    for frame in (x, xt):
                        frame[col] = frame[col].cat.add_categories(["__OTHER__"]).where(frame[col].isin(keep), "__OTHER__")
                for frame in (x, xt):
                    frame[col] = frame[col].cat.set_categories(levels)
            rule = test.party_recent_yea.fillna(tr.y.mean())
            if "party_rule" in pred:
                assert np.array_equal(rule >= .5, pred.party_rule >= .5)
            pred["party_rule"] = rule
            for kind, feats in [("context", CONTEXT), ("history", CONTEXT + HISTORY)]:
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=.1, random_state=0,
                                                     categorical_features="from_dtype")
                clf.fit(x[feats], tr.y)
                pred[f"{window}_{kind}"] = clf.predict_proba(xt[feats])[:, 1]
                print(chamber, congress, window, kind, len(tr), "training votes", flush=True)
            del x, xt, tr
        pred.to_parquet(root / RESULTS / f"window_predictions_{chamber}_{congress}.parquet", index=False)


def evaluate(chamber):
    models = ["party_rule", "recent_context", "recent_history", "expanded_context", "expanded_history"]
    pairs = [(2, 1), (4, 3), (3, 1), (4, 2), (4, 0)]
    preds = pd.concat([pd.read_parquet(RESULTS / f"window_predictions_{chamber}_{t}.parquet")
                       for t in (116, 117, 118)], ignore_index=True)
    return paired_comparisons(chamber, preds, models, pairs)


def paired_comparisons(chamber, preds, models, pairs):
    """Report accuracy differences for paired, whole-roll-call bootstrap draws."""
    rows = []
    for subset, mask in [("all votes", preds.y.notna()), ("defections", preds.defect.eq(1))]:
        rng = np.random.default_rng(2026)
        pooled = np.zeros((REPLICATES, 1 + len(models)))
        records = []
        for congress, fold in preds.groupby("congress"):
            votes = fold.loc[mask.loc[fold.index]]
            hits = votes[models].ge(.5).eq(votes.y, axis=0)
            hits.insert(0, "votes", 1)
            # Resample whole calls, including those with zero eligible defections.
            calls = hits.groupby(votes.rollnumber).sum().reindex(fold.rollnumber.unique(), fill_value=0)
            draws = np.empty_like(pooled)
            units = calls.to_numpy()
            for i in range(0, REPLICATES, 64):
                size = min(64, REPLICATES-i)
                draws[i:i+size] = units[rng.integers(len(calls), size=(size, len(calls)))].sum(axis=1)
            pooled += draws
            records.append((congress, units.sum(axis=0), draws))
        records.append(("all", sum(t for _, t, _ in records), pooled))
        for congress, totals, draws in records:
            acc = 100 * totals[1:] / totals[0]
            for a,b in pairs:
                ci = np.percentile(100*(draws[:,a+1]-draws[:,b+1])/draws[:,0], [2.5,97.5])
                rows.append(dict(chamber=chamber, congress=congress, subset=subset, votes=int(totals[0]),
                                 model=models[a], reference=models[b], accuracy=acc[a], reference_accuracy=acc[b],
                                 gain_pp=acc[a]-acc[b], low95_pp=ci[0], high95_pp=ci[1]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=["House", "Senate"])
    args = ap.parse_args()
    if args.train:
        train(args.train)
    else:
        pd.DataFrame([r for chamber in ["House","Senate"] for r in evaluate(chamber)]).to_csv(
            RESULTS / "training_window_comparison.csv", index=False)
