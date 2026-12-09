"""Run with .venv/bin/python nueralnetwork.py from the project root.

Default: train on 103–118 and evaluate on the available 119th-Congress votes.
Use --rolling to reproduce the earlier 116th–118th comparison.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.compare_personal_history import CONTEXT, HISTORY, KEY

from scripts.compare_training_windows import paired_comparisons

ROOT = Path(__file__).resolve().parent
CATEGORICAL = ["party", "vote_question", "bill_type"]
WINDOWS = {"recent": 114, "expanded": 103}
TEST_CONGRESSES = (116, 117, 118)
RESULTS = ROOT / "results"
BATCH_SIZE = 1024
EPOCHS = 12
HIDDEN = 32
SEED = 42


def party_offset(frame, fallback):
    probability = frame.party_recent_yea.fillna(fallback).to_numpy(dtype=np.float32)
    return logit(np.clip(probability, 1e-4, 1 - 1e-4))


def train_network(train, features, offset):
    numeric = [col for col in features if col not in CATEGORICAL]
    encoder = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CATEGORICAL),
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
    ], sparse_threshold=1.0)
    x = encoder.fit_transform(train[features]).astype(np.float32)
    y = train.y.to_numpy(dtype=np.float32)
    rng = np.random.default_rng(SEED)

    # A zero output layer starts the network at the party-rule forecast.
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    w2 = np.zeros(HIDDEN, dtype=np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    params = [w1, b1, w2, b2]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(len(y))
        total_loss = 0.0
        for start in range(0, len(y), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            batch = x[idx]
            hidden = np.maximum(batch @ w1 + b1, 0)
            logits = offset[idx] + hidden @ w2 + b2
            total_loss += np.sum(np.logaddexp(0, logits) - y[idx] * logits)
            error = (expit(logits) - y[idx]) / len(idx)
            delta = error[:, None] * w2 * (hidden > 0)
            gradients = [batch.T @ delta, delta.sum(axis=0), hidden.T @ error, error.sum()]

            # Adam updates for binary cross-entropy.
            step += 1
            for p, m, v, g in zip(params, first, second, gradients):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= 0.001 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        print(f"  epoch {epoch + 1:2d}  training log loss {total_loss / len(y):.4f}", flush=True)
    return encoder, params


def train_fold(chamber, start, congress, output, prediction_path):
    features = CONTEXT + HISTORY
    data = pd.read_parquet(ROOT / "data" / "processed" / f"expanded_{chamber}.parquet",
                           columns=KEY + ["y", "defect"] + features,
                           filters=[("congress", ">=", start), ("congress", "<=", congress)])
    data = data.sort_values(KEY)
    train = data.loc[data.congress.between(start, congress - 1)]
    test = data.loc[data.congress.eq(congress)]
    fallback = float(train.y.mean())
    train_offset = party_offset(train, fallback)
    test_offset = party_offset(test, fallback)
    predictions = test[KEY + ["y", "defect"]].copy()
    predictions["party_rule"] = test.party_recent_yea.fillna(fallback)

    for name, inputs in [("context", CONTEXT), ("history", features)]:
        print(f"{chamber} {name}: training on {len(train):,} votes", flush=True)
        encoder, params = train_network(train, inputs, train_offset)
        w1, b1, w2, b2 = params
        x = encoder.transform(test[inputs]).astype(np.float32)
        predictions[name] = expit(test_offset + np.maximum(x @ w1 + b1, 0) @ w2 + b2)
        joblib.dump(dict(features=inputs, encoder=encoder, w1=w1, b1=b1, w2=w2, b2=b2,
                         party_fallback=fallback, train_congresses=list(range(start, congress))),
                    output / f"{chamber}_{name}.joblib")

    temporary = prediction_path.with_suffix(".tmp.parquet")
    predictions.to_parquet(temporary, index=False)
    temporary.replace(prediction_path)
    for name in ["party_rule", "context", "history"]:
        correct = predictions[name].ge(0.5).eq(predictions.y)
        print(f"{chamber} {name}: test Congress {congress} accuracy {correct.mean():.2%}, "
              f"accuracy on actual defections {correct[predictions.defect.eq(1)].mean():.2%}")


def compare_chamber(chamber):
    folds = []
    models = ["party_rule"]
    pairs = []
    for window in WINDOWS:
        for kind in ("context", "history"):
            nn = f"nn_{window}_{kind}"
            tree = f"tree_{window}_{kind}"
            models.extend([nn, tree])
            pairs.extend([(nn, tree), (nn, "party_rule"), (tree, "party_rule")])
        for family in ("nn", "tree"):
            pairs.append((f"{family}_{window}_history", f"{family}_{window}_context"))
    for family in ("nn", "tree"):
        for kind in ("context", "history"):
            pairs.append((f"{family}_expanded_{kind}", f"{family}_recent_{kind}"))

    for congress in TEST_CONGRESSES:
        trees = pd.read_parquet(RESULTS / f"window_predictions_{chamber}_{congress}.parquet")
        fold = trees.rename(columns={f"{window}_{kind}": f"tree_{window}_{kind}"
                                     for window in WINDOWS for kind in ("context", "history")})
        fold = fold.set_index(KEY, verify_integrity=True).sort_index()
        if set(fold.index.get_level_values("congress")) != {congress}:
            raise ValueError(f"Unexpected Congress in saved tree predictions for {chamber} {congress}")

        for window, start in WINDOWS.items():
            output = RESULTS / f"neural_network_{start}_{congress - 1}"
            path = output / f"{chamber}_{congress}_predictions.parquet"
            if path.exists():
                print(f"Reusing {path.name} from {output.name}", flush=True)
            else:
                if congress == 117:
                    raise FileNotFoundError(f"Expected saved 117th-Congress predictions at {path}")
                output.mkdir(parents=True, exist_ok=True)
                train_fold(chamber, start, congress, output, path)
            nn = pd.read_parquet(path).set_index(KEY, verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(fold.index, nn.index)
            for label in ("y", "defect"):
                pd.testing.assert_series_equal(fold[label], nn[label], check_dtype=False)
            if not np.array_equal(fold.party_rule >= 0.5, nn.party_rule >= 0.5):
                raise ValueError(f"Party-rule predictions differ for {chamber} {congress}")
            for kind in ("context", "history"):
                fold[f"nn_{window}_{kind}"] = nn[kind]
        if not all(fold[col].between(0, 1).all() for col in models):
            raise ValueError(f"Invalid probabilities for {chamber} {congress}")
        folds.append(fold.reset_index())

    predictions = pd.concat(folds, ignore_index=True)
    positions = [(models.index(model), models.index(reference)) for model, reference in pairs]
    return paired_comparisons(chamber, predictions, models, positions)


def final_comparison(chamber):
    start, test = 103, 119
    output = RESULTS / f"neural_network_{start}_{test - 1}"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{chamber}_{test}_predictions.parquet"
    if not path.exists():
        train_fold(chamber, start, test, output, path)
    predictions = pd.read_parquet(path)
    if set(predictions.congress) != {test} or predictions.duplicated(KEY).any():
        raise ValueError(f"Invalid final test keys in {path}")
    models = ["party_rule", "context", "history"]
    comparisons = paired_comparisons(chamber, predictions, models, [(2, 1), (2, 0), (1, 0)])
    return [row for row in comparisons if row["congress"] == test]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rolling", action="store_true", help="Run the earlier rolling comparison")
    args = parser.parse_args()
    evaluate = compare_chamber if args.rolling else final_comparison
    with threadpool_limits(limits=1, user_api="blas"):
        rows = [row for chamber in ("House", "Senate") for row in evaluate(chamber)]
    comparison = pd.DataFrame(rows)
    destination = RESULTS / ("neural_network_rolling_comparison.csv" if args.rolling
                             else "neural_network_final_119.csv")
    comparison.to_csv(destination, index=False)
    display = comparison.loc[comparison.congress.eq("all")] if args.rolling else comparison
    print(display.round(3).to_string(index=False))
    print(f"Saved results to {destination}")
