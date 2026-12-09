"""From the project root: .venv/bin/python scripts/compare_personal_history.py

Paired rolling-origin experiment. CSV accuracy and interval columns use percentage
points (0–100). The bootstrap conditions on fitted models and test Congresses.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

CONTEXT = ["party", "vote_question", "bill_type", "session", "position_in_congress",
           "party_controls_chamber", "same_party_as_president", "party_recent_yea"]
HISTORY = ["prev_party_loyalty", "prev_participation_rate", "tenure", "is_freshman"]
KEY = ["congress", "rollnumber", "icpsr"]
RESULTS = Path("results")
REPLICATES = 10000


def predict(chamber):
    cols = KEY + ["date", "y"] + CONTEXT + HISTORY
    df = pd.read_parquet(f"data/processed/full_{chamber}.parquet", columns=cols)
    presidents = pd.read_csv("data/HSall_members.csv", usecols=["icpsr", "chamber"])
    president_ids = presidents.loc[presidents.chamber.eq("President"), "icpsr"]
    unmatched = df.party.isna()
    assert df.loc[unmatched, "icpsr"].isin(president_ids).all()
    df = df.loc[~unmatched].sort_values(KEY).copy()
    assert not df.duplicated(KEY).any()
    # Republican control at the start of the 117th Senate, before inauguration.
    if chamber == "Senate":
        early = df.congress.eq(117) & (pd.to_datetime(df.date) < "2021-01-20") & df.party.isin(["R", "D"])
        df.loc[early, "party_controls_chamber"] = df.loc[early, "party"].eq("R").astype(int)
    predictions = []
    for congress in (116, 117, 118):
        train = df.loc[df.congress.between(114, congress - 1)].copy()
        test = df.loc[df.congress.eq(congress)].copy()
        for col in ["party", "vote_question", "bill_type"]:
            train[col] = train[col].astype("category").cat.remove_unused_categories()
            test[col] = test[col].astype("category").cat.set_categories(train[col].cat.categories)
        pred = test[KEY + ["y"]].copy()
        pred["party_rule"] = test.party_recent_yea.fillna(train.y.mean())
        for name, features in [("context", CONTEXT), ("history", CONTEXT + HISTORY)]:
            model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                   categorical_features="from_dtype", random_state=0)
            model.fit(train[features], train.y)
            pred[name] = model.predict_proba(test[features])[:, 1]
        predictions.append(pred)
        print(chamber, congress, "complete", flush=True)
    return pd.concat(predictions, ignore_index=True)


def summarize(chamber, pred):
    models = ["party_rule", "context", "history"]
    hits = pred[models].ge(0.5).eq(pred.y, axis=0)
    hits["votes"] = 1
    calls = hits.groupby([pred.congress, pred.rollnumber]).sum()
    rng = np.random.default_rng(2026)
    records = []
    pooled_counts = np.zeros((REPLICATES, 2))
    for congress, group in calls.groupby(level="congress"):
        totals = group.sum()
        units = np.column_stack([group.history - group.context, group.votes])
        draws = np.empty_like(pooled_counts)
        for start in range(0, REPLICATES, 100):
            idx = rng.integers(len(group), size=(100, len(group)))
            draws[start:start + 100] = units[idx].sum(axis=1)
        pooled_counts += draws
        records.append((congress, len(group), totals, draws))
    records.append(("all", len(calls), calls.sum(), pooled_counts))
    rows = []
    for congress, n_calls, totals, draws in records:
        lo, hi = np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5])
        acc = 100 * totals[models] / totals.votes
        rows.append(dict(chamber=chamber, congress=congress, roll_calls=n_calls,
                         votes=int(totals.votes), **acc.to_dict(),
                         gain_pp=acc.history - acc.context, low95_pp=lo, high95_pp=hi))
    return rows


if __name__ == "__main__":
    summaries = []
    for chamber in ["House", "Senate"]:
        pred = predict(chamber)
        pred.to_parquet(RESULTS / f"clean_history_predictions_{chamber}.parquet", index=False)
        summaries.extend(summarize(chamber, pred))
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / "clean_history_accuracy.csv", index=False)
    print(summary.round(3).to_string(index=False))
