"""Score saved pre-vote Yea/Nay predictions against post-vote party labels."""
import pandas as pd

from compare_personal_history import KEY, RESULTS


def load_votes(chamber):
    pred = pd.read_parquet(RESULTS / f"clean_history_predictions_{chamber}.parquet")
    labels = pd.read_parquet(f"data/processed/full_{chamber}.parquet",
                             columns=KEY + ["party", "y", "defect", "vote_question"])
    labels = labels.loc[labels.party.notna() & labels.congress.isin(pred.congress.unique())]
    data = pred.merge(labels, on=KEY, how="left", validate="one_to_one",
                      suffixes=("", "_source"))
    assert data.y.eq(data.y_source).all()
    return data


def label_votes(data):
    major = data.loc[data.party.isin(["D", "R"])].copy()
    groups = major.groupby(["congress", "rollnumber", "party"]).y
    margin = 2 * groups.transform("sum") - groups.transform("size")
    assert major.defect.isna().eq(margin.eq(0)).all()
    eligible = major.loc[margin.ne(0)].copy()
    defect = eligible.y.ne(margin.loc[eligible.index].gt(0))
    assert defect.eq(eligible.defect).all()
    eligible["outcome"] = defect.map({True: "defected", False: "followed party"})
    return eligible


def evaluate(chamber):
    eligible = label_votes(load_votes(chamber))
    rows = []
    for outcome, votes in eligible.groupby("outcome"):
        correct = votes[["party_rule", "context", "history"]].ge(0.5).eq(votes.y, axis=0)
        fixes = (~correct.context & correct.history).sum()
        losses = (correct.context & ~correct.history).sum()
        rows.append(dict(chamber=chamber, outcome=outcome, votes=len(votes),
                         **correct.sum().add_suffix("_correct").to_dict(),
                         **(100 * correct.mean()).add_suffix("_accuracy_pct").to_dict(),
                         history_fixes=fixes, history_new_errors=losses, net_correct=fixes-losses))
    return rows


if __name__ == "__main__":
    results = pd.DataFrame([row for chamber in ["House", "Senate"] for row in evaluate(chamber)])
    results.to_csv(RESULTS / "clean_defection_comparison.csv", index=False)
    print(results.round(3).to_string(index=False))
