"""Train on Congresses 103–118 and compare with saved neural-network votes in 119."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.compare_training_windows import KEY, paired_comparisons, train

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
START = 103
TEST = 119


def compare_holdout(chamber):
    nn_path = RESULTS / f"neural_network_{START}_{TEST - 1}" / f"{chamber}_{TEST}_predictions.parquet"
    nn = pd.read_parquet(nn_path).set_index(KEY).sort_index()
    train(chamber, tests=(TEST,), windows={"expanded": START}, root=ROOT)
    tree_path = RESULTS / f"window_predictions_{chamber}_{TEST}.parquet"
    tree = pd.read_parquet(tree_path).set_index(KEY).sort_index()
    if not tree.index.is_unique or not nn.index.is_unique:
        raise ValueError(f"Duplicate {chamber} test vote keys")
    pd.testing.assert_index_equal(nn.index, tree.index)
    for field in ("y", "defect"):
        pd.testing.assert_series_equal(nn[field], tree[field], check_dtype=False)
    np.testing.assert_allclose(nn.party_rule, tree.party_rule)

    votes = tree.rename(columns={"expanded_context": "tree_context", "expanded_history": "tree_history"})
    votes["nn_context"] = nn.context
    votes["nn_history"] = nn.history
    models = ["party_rule", "tree_context", "tree_history", "nn_context", "nn_history"]
    if not all(votes[col].between(0, 1).all() for col in models):
        raise ValueError(f"Invalid probabilities for {chamber}")
    pairs = [(3, 1), (4, 2), (2, 1), (4, 3), (1, 0), (2, 0), (3, 0), (4, 0)]
    rows = paired_comparisons(chamber, votes.reset_index(), models, pairs)
    return [row for row in rows if row["congress"] == TEST]


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        rows = [row for chamber in ("House", "Senate") for row in compare_holdout(chamber)]
    comparison = pd.DataFrame(rows)
    destination = RESULTS / "boosted_trees_vs_nn_final_119.csv"
    comparison.to_csv(destination, index=False)
    print(comparison.round(3).to_string(index=False))
    print(f"Saved results to {destination}")
