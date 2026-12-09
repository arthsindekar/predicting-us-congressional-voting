"""Paired bootstrap within Congress and additive decomposition of House accuracy."""
import numpy as np
import pandas as pd

from compare_personal_history import RESULTS, REPLICATES
from evaluate_clean_defections import load_votes, label_votes


def house_vote_types(data):
    net = ((data.history >= .5) == data.y).astype(int) - ((data.context >= .5) == data.y).astype(int)
    table = data.assign(net=net).groupby(["congress", "vote_question"], dropna=False).net.agg(
        votes="size", net_correct="sum").reset_index()
    totals = table.groupby("congress").votes.transform("sum")
    table["contribution_pp"] = 100 * table.net_correct / totals
    table.to_csv(RESULTS / "house_history_by_vote_type.csv", index=False)
    pivot = table.pivot(index="vote_question", columns="congress", values="contribution_pp").fillna(0)
    pivot["swing_117_to_118"] = pivot[118] - pivot[117]
    print(pivot.nlargest(5, "swing_117_to_118").round(3))
    print(pivot.nsmallest(3, "swing_117_to_118").round(3))


def compare(chamber):
    data = load_votes(chamber)
    if chamber == "House":
        house_vote_types(data)
    eligible = label_votes(data)
    for model in ["context", "history", "party_rule"]:
        eligible[model] = (eligible[model] >= .5) == eligible.y
    rows = []
    for outcome, group in eligible.groupby("outcome"):
        rng = np.random.default_rng(2026)
        pooled = np.zeros((REPLICATES, 2))
        records = []
        for congress, votes in group.groupby("congress"):
            ids = data.loc[data.congress.eq(congress), "rollnumber"].unique()
            calls = votes.groupby("rollnumber").agg(votes=("y", "size"), context=("context", "sum"),
                        history=("history", "sum"), party_rule=("party_rule", "sum")).reindex(ids, fill_value=0)
            units = np.column_stack([calls.history - calls.context, calls.votes])
            draws = np.empty_like(pooled)
            for start in range(0, REPLICATES, 100):
                sampled = rng.integers(len(ids), size=(100, len(ids)))
                draws[start:start + 100] = units[sampled].sum(axis=1)
            pooled += draws
            records.append((congress, calls.sum(), draws))
        records.append(("all", sum(t for _, t, _ in records), pooled))
        for congress, totals, draws in records:
            gain = 100 * (totals.history - totals.context) / totals.votes
            lo, hi = np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5])
            rows.append(dict(chamber=chamber, congress=congress, outcome=outcome, votes=totals.votes,
                             context_pct=100*totals.context/totals.votes, history_pct=100*totals.history/totals.votes,
                             rule_pct=100*totals.party_rule/totals.votes, gain_pp=gain, low95_pp=lo, high95_pp=hi))
    return rows


if __name__ == "__main__":
    table = pd.DataFrame([row for chamber in ["House", "Senate"] for row in compare(chamber)])
    table.to_csv(RESULTS / "clean_defections_by_congress.csv", index=False)
    print(table.round(3).to_string(index=False))
