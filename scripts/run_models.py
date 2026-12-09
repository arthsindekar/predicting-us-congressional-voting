"""Baselines + same-model-with/without-personal-history ablation.

Rolling-origin evaluation by congress: for each test congress t, train on congresses first..t-1 and
test on t (whole roll calls never cross splits). Hyperparameters are fixed in advance (no tuning),
so no validation congress is needed. Per-row test predictions are saved for analyze.py.
"""
import argparse, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--first", type=int, default=114)
ap.add_argument("--tests", type=int, nargs="+", default=[116, 117, 118])
ap.add_argument("--out", required=True, help="metrics CSV")
ap.add_argument("--preds", required=True, help="per-row test predictions (parquet)")
ap.add_argument("--tiers", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C", "Ar", "Br"])
a = ap.parse_args()

df = pd.read_parquet(a.data)
for c in ["party", "state", "vote_question", "bill_type"]:
    df[c] = df[c].astype("category")          # same category set across splits
# NOMINATE dim 1 re-signed so that higher = more extreme in the member's own party's direction
df["prev_nominate_dim1_rel"] = np.where(df.party == "R", df.prev_nominate_dim1,
                                        np.where(df.party == "D", -df.prev_nominate_dim1, np.nan))

CONTEXT = ["party", "vote_question", "bill_type", "session", "position_in_congress",
           "party_controls_chamber", "same_party_as_president", "party_recent_yea"]
HISTORY = ["prev_nominate_dim1", "prev_nominate_dim2", "prev_party_loyalty",
           "prev_participation_rate", "tenure", "is_freshman"]
DEMOG = ["state", "age"]
# regime-invariant variants: no raw party identity (the party's stance enters only through
# party_recent_yea and the control/president alignment flags), history expressed relative to own party
CONTEXT_REL = [c for c in CONTEXT if c != "party"]
HISTORY_REL = ["prev_nominate_dim1_rel"] + HISTORY[1:]
TIERS = {"A": ("A. Context only (no personal history)", CONTEXT),
         "B": ("B. Context + personal history", CONTEXT + HISTORY),
         "C": ("C. B + state, age", CONTEXT + HISTORY + DEMOG),
         "Ar": ("Ar. Context without raw party (regime-invariant)", CONTEXT_REL),
         "Br": ("Br. Ar + party-relative personal history", CONTEXT_REL + HISTORY_REL)}
KEEP = ["congress", "rollnumber", "icpsr", "party", "vote_question", "y", "pm_vote", "defect", "contested",
        "prev_party_loyalty", "is_freshman", "party_recent_yea"]

def evaluate(name, d, p):
    """p = P(Yea) in [0,1] (hard rules pass 0/1)."""
    y = d.y.values; yh = (p >= 0.5).astype(int)
    r = {"model": name, "n": len(d), "acc": accuracy_score(y, yh)}
    r["auc"] = roc_auc_score(y, p) if len(set(p)) > 1 else 0.5
    r["logloss"] = log_loss(y, np.clip(p, 1e-4, 1 - 1e-4))
    c = d.contested.values == 1
    r["acc_contested"] = accuracy_score(y[c], yh[c])
    m = d.defect.notna().values                      # D/R members on roll calls with a party majority
    dd, pmv, ph, pp = d[m], d.pm_vote.values[m].astype(int), yh[m], p[m]
    dfc = dd.defect.values.astype(int) == 1
    pred_def = ph != pmv                              # model disagrees with the (post-hoc) party majority
    r["n_defections"] = int(dfc.sum())
    r["defect_recall"] = pred_def[dfc].mean() if dfc.any() else np.nan
    r["defect_precision"] = dfc[pred_def].mean() if pred_def.any() else np.nan
    r["false_defect_rate"] = pred_def[~dfc].mean()    # predicted a defection that did not happen
    score = np.where(pmv == 1, 1 - pp, pp)            # P(vote != party majority)
    r["defect_auc"] = roc_auc_score(dfc, score) if len(set(score)) > 1 else 0.5
    return r

res, all_preds = [], []
for t in a.tests:
    tr, te = df[(df.congress >= a.first) & (df.congress < t)], df[df.congress == t]
    # whole roll calls only ever live in one split because the split is by congress
    assert not (set(zip(tr.congress, tr.rollnumber)) & set(zip(te.congress, te.rollnumber)))
    pr, times, fold = te[KEEP].copy(), {}, []

    # ---- baselines
    fold.append(evaluate("B0 Always Yea (train majority class)", te, np.full(len(te), float(tr.y.mean() >= 0.5))))
    # B1: every member of party p gets Yea iff p's Yea share on its 25 most recent earlier roll calls
    # of this vote type was >= 0.5 (see preprocess.py); score = that share
    pr["p_B1"] = te.party_recent_yea.fillna(tr.y.mean()).values
    fold.append(evaluate("B1 Party-only pre-vote rule (party's recent Yea share, same vote type)", te, pr.p_B1.values))
    tp, tq, ep = tr.party.astype(str), tr.vote_question.astype(str), te.party.astype(str)
    rule, glob = tr.y.groupby([tp, tq]).mean(), tr.y.groupby(tp).mean()
    static = rule.reindex(pd.MultiIndex.from_arrays([ep, te.vote_question.astype(str)])).values
    static = np.where(np.isnan(static), ep.map(glob).fillna(tr.y.mean()).values, static)
    fold.append(evaluate("B1s Static party x vote type rule (checkpoint version)", te, (static >= 0.5).astype(float)))
    imp = tr[["prev_nominate_dim1", "prev_nominate_dim2"]].mean()
    Xn = lambda d: d[["prev_nominate_dim1", "prev_nominate_dim2"]].fillna(imp).fillna(0).values
    lr = LogisticRegression(max_iter=1000).fit(Xn(tr), tr.y)
    fold.append(evaluate("B2 Prev-congress NOMINATE logistic regression", te, lr.predict_proba(Xn(te))[:, 1]))
    fold.append(evaluate("B3 ORACLE: party majority on this roll call (post-hoc, reference only)", te,
                         np.where(te.pm_vote.notna(), te.pm_vote.fillna(0), 1.0)))
    # ---- same model, three feature sets
    for k in a.tiers:
        name, feats = TIERS[k]
        s = time.perf_counter()
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0,
                                             categorical_features="from_dtype")
        clf.fit(tr[feats], tr.y)
        times[k] = round(time.perf_counter() - s, 1)
        pr["p_" + k] = clf.predict_proba(te[feats])[:, 1]
        fold.append(evaluate("M" + name, te, pr["p_" + k].values))

    for r in fold:
        r.update(test_congress=t, train=f"{a.first}-{t-1}")
    res += fold
    all_preds.append(pr)
    print(f"\n=== test congress {t} | train {a.first}-{t-1}: {len(tr):,} rows | test {len(te):,} rows, "
          f"{fold[0]['n_defections']:,} defections | fit seconds {times}")
    cols = ["model", "acc", "acc_contested", "auc", "defect_recall", "defect_precision", "false_defect_rate", "defect_auc"]
    print(pd.DataFrame(fold)[cols].round(3).to_string(index=False))

out = pd.DataFrame(res)
out.to_csv(a.out, index=False)
pd.concat(all_preds).to_parquet(a.preds, index=False)
