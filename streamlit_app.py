"""Explore saved 119th-Congress predictions without training a model."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Congressional Vote Explorer", page_icon="🏛️", layout="centered")


@st.cache_data
def load(chamber):
    results = ROOT / "results"
    nn = pd.read_parquet(results / "neural_network_103_118" / f"{chamber}_119_predictions.parquet")
    trees = pd.read_parquet(results / f"window_predictions_{chamber}_119.parquet")
    keys = ["icpsr", "rollnumber", "congress"]
    votes = nn.merge(trees[keys + ["expanded_history", "expanded_context"]], on=keys, validate="1:1")
    if len(votes) != len(nn) or len(votes) != len(trees):
        raise ValueError("Prediction files contain different votes")
    members = pd.read_parquet(ROOT / "explorer/members.parquet").query("chamber == @chamber")
    calls = pd.read_parquet(ROOT / "explorer/rollcalls.parquet").query("chamber == @chamber")
    members = members[members.icpsr.isin(votes.icpsr)].sort_values("bioname").set_index("icpsr")
    calls = calls.fillna("").sort_values(["date","rollnumber"], ascending=False).set_index("rollnumber")
    return votes, members, calls


def direction(p):
    return "Yea" if p >= 0.5 else "Nay"


st.title("Congressional Vote Explorer")
st.write("Explore how three methods predicted individual votes in the 119th Congress. The models trained on Congresses 103–118.")
chamber = st.radio("Chamber", ["House", "Senate"], horizontal=True)
votes, members, calls = load(chamber)
history = st.toggle("Include the legislator’s personal voting history", value=True)
variant = "history" if history else "context"
member_key = f"member_{chamber}"
roll_key = f"roll_{chamber}"
if st.button("Find a vote where the models disagreed"):
    choices = votes[["party_rule", variant, f"expanded_{variant}"]].ge(.5)
    example = votes.loc[choices.any(axis=1) & ~choices.all(axis=1)].sample(1).iloc[0]
    st.session_state[member_key] = int(example.icpsr)
    st.session_state[roll_key] = int(example.rollnumber)

def member_label(i):
    person = members.loc[i]
    party = {100: "D", 200: "R"}.get(person.party_code, "Other")
    return f"{person.bioname} ({party}, {person.state_abbrev})"

member = st.selectbox("Legislator", members.index.tolist(), format_func=member_label, key=member_key)
individual = votes[votes.icpsr.eq(member)].set_index("rollnumber")
available = calls.index[calls.index.isin(individual.index)].tolist()
if st.session_state.get(roll_key) not in available:
    st.session_state[roll_key] = available[0]

def roll_label(i):
    call = calls.loc[i]
    return f"{call.date} · #{i} · {call.vote_question} {call.bill_number}".strip()

roll = st.selectbox("Roll call", available, format_func=roll_label, key=roll_key)
call = calls.loc[roll]
if call.vote_desc:
    st.write(call.vote_desc)
row = individual.loc[roll]
st.subheader("Pre-vote predictions")
for col, (name, score) in zip(st.columns(3), [
    ("Recent-party rule", row.party_rule), ("Boosted trees", row[f"expanded_{variant}"]),
    ("Neural network", row[variant])]):
    col.metric(name, direction(score))
    col.caption(f"Yea score: {score:.1%}")
if st.toggle("Reveal actual vote", key=f"reveal_{chamber}_{member}_{roll}"):
    actual = direction(row.y)
    st.subheader(f"Recorded vote: {actual}")
    if pd.isna(row.defect):
        st.write("Party-line comparison unavailable for this vote.")
    elif row.defect:
        st.write("The legislator voted against their party’s majority.")
    else:
        st.write("The legislator voted with their party’s majority.")
    matched = [name for name, score in [("Party rule",row.party_rule), ("Boosted trees",row[f"expanded_{variant}"]), ("Neural network",row[variant])] if direction(score) == actual]
    st.write("Correct forecasts: " + (", ".join(matched) or "None"))
with st.expander("How to read the predictions"):
    st.write("A Yea score of 50% or more produces a Yea forecast. The party rule uses earlier votes. The models also use vote context. Switching on personal history adds past party loyalty, participation, tenure, and freshman status. Actual party majorities are used after the vote to identify defections.")
st.caption(f"Voteview historical snapshot · {chamber} through {calls.date.max()} · {len(votes):,} member votes")
