# Predicting U.S. Congressional Voting Behavior
**APPLICATION LIVE ON https://predicting-us-congressional-voting.streamlit.app**

**Does a legislator’s own voting history help predict their next vote once we already know their party and the question being voted on?** This project tests that question using U.S. House and Senate roll calls from [Voteview](https://voteview.com/data). It compares a recent-party voting rule, gradient-boosted decision trees, and a small neural network. Each learned model is trained twice on the same votes, first with political and vote context alone, then with four additional features describing the individual legislator.

On the reserved 119th-Congress test, personal history raised the House neural network’s accuracy from **85.28% to 86.56%**, bringing it level with the party rule. In the Senate, the history network reached **85.11%**, ahead of the party rule’s **80.67%**, although the context-only network already achieved **84.97%**. The experiment therefore asks two separate questions: how much personalization helps a given model, and how well that model performs against a simple forecast.

## Final results

Models trained on Congresses **103–118**. The final test contains **370,589 member votes** from the available portion of Congress 119. The House snapshot ends September 16, 2026, and the Senate snapshot ends September 30, 2026. All methods in each row were scored on the same votes.

| Chamber and test subset | Member votes | Party rule | Trees, context | Trees, with history | Neural net, context | Neural net, with history |
|---|---:|---:|---:|---:|---:|---:|
| House, all votes | 281,818 | 86.56% | 86.34% | 86.19% | 85.28% | 86.56% |
| Senate, all votes | 88,771 | 80.67% | 81.21% | 80.76% | 84.97% | 85.11% |
| House, actual defections | 11,177 | 31.84% | 30.69% | 33.67% | 29.31% | 33.83% |
| Senate, actual defections | 3,282 | 28.34% | 33.46% | 31.78% | 25.26% | 28.21% |

A **defection** is a recorded vote against the majority of the member’s own party on that roll call. The defection rows measure how often the pre-vote Yea/Nay prediction was correct among Democrats and Republicans who actually broke ranks. Tied party votes and members outside those two parties are excluded from this subset.

- **House:** Adding history to the neural network gained **1.29 percentage points** overall (paired 95% interval **+0.36 to +2.21**). For boosted trees, adding history improved accuracy on defections by **2.98 points** (**+0.11 to +6.27**).
- **Senate:** The history network beat the history-enabled trees by **4.35 points** overall (**+3.24 to +5.51**). Adding history to the network itself gained just **0.14 points** (**−0.73 to +1.03**).
- **Across time:** In the earlier 116th–118th tests pooled together, adding history to the expanded-window neural network gained **1.10 points** overall in the Senate and changed House accuracy by **−0.14 points**. The value of a member’s past votes varied by chamber and test period.

The result CSVs include the exact sample sizes, accuracies, paired differences in percentage points, and confidence intervals. [Final head-to-head comparison](results/boosted_trees_vs_nn_final_119.csv) · [Rolling comparison](results/neural_network_rolling_comparison.csv)

## Data and preprocessing

The source data arrives in three CSVs. The counts below describe the snapshot used for the published results.

| Voteview file | Rows | What one record describes |
|---|---:|---|
| `HSall_votes.csv` | 26,401,508 | One member’s voting record on one roll call, including the cast code. |
| `HSall_rollcalls.csv` | 113,568 | One roll call, including its date, chamber, bill number, question and result. |
| `HSall_members.csv` | 51,064 | A member in a particular Congress and chamber, including their ID, party and biographical information. |

The preprocessing script uses DuckDB to join votes to members by Congress, chamber and member ID (`icpsr`), and to roll calls by Congress, chamber and roll number. Cast codes 1–3 become Yea and 4–6 become Nay, including paired and announced votes. Other codes are excluded from the prediction target. The clean build removes presidential records and retrospective ideology scores. It creates separate House and Senate Parquet files, each with one row per legislator’s Yea/Nay vote. Congress 102 supplies earlier voting records for the first modeled Congress.

| Processed data | Congresses 103–118 | Partial Congress 119 |
|---|---:|---:|
| House | 8,402,371 | 281,818 |
| Senate | 1,046,537 | 88,771 |

### Inputs and models

| Feature set | Inputs |
|---|---|
| **Context only** | Party, vote question, bill type, session, time within the Congress, whether the member’s party controls the chamber, whether it holds the presidency, and its recent Yea share. |
| **Context plus history** | All eight context features, plus prior-Congress party loyalty, prior-Congress participation, number of earlier Congresses served, and freshman status. |

The **party rule** uses the party’s Yea share across up to 25 earlier roll calls of the same vote type in that chamber. With fewer than five such calls, it uses recent calls across vote types. A share of at least 50% predicts Yea. The rule updates as earlier roll-call outcomes become available, including earlier votes during a test Congress. This represents forecasting one roll call at a time. The actual majority on the current roll call is used afterward to label defections.

The **boosted trees** use scikit-learn’s histogram gradient boosting classifier with a learning rate of 0.1 and up to 300 iterations. The **neural network** starts with the recent-party forecast expressed as log odds and learns an adjustment. It uses one hidden layer with 32 ReLU units, mini-batches of 1,024 votes, and 12 epochs of Adam optimization. Both models predict Yea at a probability of 0.5 or higher. [Boosted-tree implementation](scripts/compare_training_windows.py) · [Neural network implementation](nueralnetwork.py)

### Time-based evaluation

| Test Congress | Recent training window | Expanded training window |
|---|---|---|
| 116th | 114th–115th | 103rd–115th |
| 117th | 114th–116th | 103rd–116th |
| 118th | 114th–117th | 103rd–117th |
| 119th, final holdout | — | 103rd–118th |

All votes from a single roll call stay together. To estimate uncertainty in the accuracy differences, the evaluation resamples whole roll calls **10,000 times** within each test Congress, scoring both methods on the same sampled calls. Overall accuracy gives each member vote equal weight. The intervals describe uncertainty within these test periods; performance in a later Congress may differ.

## Run the project

Run the commands below from the repository root. To inspect the published findings, open the linked result CSVs directly. The following steps are for rebuilding data, fitting models, or regenerating the comparisons.

### 1. Create the Python environment

The project environment used Python **3.13.5**. These are the package versions used for the main experiments.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install duckdb==2.0.0 numpy==2.5.4 pandas==3.1.1 pyarrow==26.0.1 \
  scikit-learn==1.9.1 scipy==1.18.1 joblib==1.6.0 threadpoolctl==3.8.0
```

### 2. Download the data and build the modeling tables

The `data/` directory is excluded from Git. Download the three Voteview exports into it. These commands target macOS or Linux.

```bash
mkdir -p data/processed results
curl -fL https://voteview.com/static/data/out/votes/HSall_votes.csv -o data/HSall_votes.csv
curl -fL https://voteview.com/static/data/out/rollcalls/HSall_rollcalls.csv -o data/HSall_rollcalls.csv
curl -fL https://voteview.com/static/data/out/members/HSall_members.csv -o data/HSall_members.csv

for chamber in House Senate; do
  python scripts/preprocess.py --chamber "$chamber" --first 103 --last 119 --clean \
    --out "data/processed/expanded_${chamber}.parquet"
done
```

Voteview updates these exports. A newer download may contain additional votes or revisions. To reproduce the reported numbers exactly, use matching input files. Keep predictions and models generated from different snapshots in separate working copies.

<details>
<summary>SHA-256 checksums for the original snapshot</summary>

```text
84eca8a15b9bfe3b50e37c346b9d9fe1198338c5b4bbfceef1114b27059e226e  HSall_votes.csv
98fcc6eac8d966557c4f10c3a64aaee321b88b68522bf339ee18da858f5b1988  HSall_rollcalls.csv
d78f55120b59534e99f30541469325059f953b210f0ddb6ebb54601c9303c0f6  HSall_members.csv
```

</details>

### 3. Run the final 119th-Congress comparison

```bash
python nueralnetwork.py
python boosted_trees.py
```

The filename `nueralnetwork.py` matches the repository spelling. The first command trains or reuses the House and Senate networks and writes [the neural-network holdout summary](results/neural_network_final_119.csv). When a chamber’s final prediction file already exists under `results/neural_network_103_118/`, the script reuses it. For a fresh fit, move that directory aside first. The second command fits both boosted-tree variants, checks that their test rows and labels match the saved neural-network predictions, and writes [the final model comparison](results/boosted_trees_vs_nn_final_119.csv).

### 4. Reproduce the earlier rolling-window experiments

```bash
python scripts/compare_training_windows.py --train House
python scripts/compare_training_windows.py --train Senate
python scripts/compare_training_windows.py
python nueralnetwork.py --rolling
```

The first two commands fit the boosted trees for the three earlier test Congresses. The third summarizes those results. The fourth compares the neural networks, boosted trees and party rule on matched votes. It reuses saved neural-network predictions, including the original 117th-Congress runs in `results/neural_network_114_116/` and `results/neural_network_103_116/`.

If rebuilding the rolling experiment entirely from raw data in a fresh results directory, generate the two required 117th-Congress runs **before** invoking `--rolling`:

```bash
python - <<'PY'
from threadpoolctl import threadpool_limits
from nueralnetwork import RESULTS, train_fold

with threadpool_limits(limits=1, user_api="blas"):
    for start in (114, 103):
        output = RESULTS / f"neural_network_{start}_116"
        output.mkdir(parents=True, exist_ok=True)
        for chamber in ("House", "Senate"):
            path = output / f"{chamber}_117_predictions.parquet"
            train_fold(chamber, start, 117, output, path)
PY
```

## Repository guide

| Path | Purpose |
|---|---|
| [scripts/preprocess.py](scripts/preprocess.py) | Creates chamber-level modeling tables from the raw Voteview exports. |
| [nueralnetwork.py](nueralnetwork.py) | Trains the neural networks, saves model weights and predictions, and evaluates rolling or final results. |
| [boosted_trees.py](boosted_trees.py) | Runs the final matched comparison of trees, neural networks and the party rule. |
| [scripts/compare_training_windows.py](scripts/compare_training_windows.py) | Trains rolling-window trees and computes paired accuracy differences and intervals. |
| [results/](results/) | Contains predictions, model artifacts and evaluation tables. Files beginning with `pilot_` and `scale_` are earlier feasibility runs. |
| [Rolling-test figure](results/rolling_nn_history_gain.svg) | Shows the change in neural-network accuracy when personal history is added, by chamber and Congress. |
