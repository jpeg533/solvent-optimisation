"""Streamlit UI for the solvent optimiser.

Run with:  streamlit run streamlit_app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from blend_search import Problem, find_optimal_blend, find_pair_blends, find_triple_blends, is_feasible

EXAMPLE_DATA = Path(__file__).parent / "tests" / "data" / "hsp_solvents.csv"

st.set_page_config(page_title="Solvent Optimiser", layout="wide")
st.title("Solvent Optimiser")
st.caption("Find solvent blends whose combined properties match a target.")

# --- 1. Data ---------------------------------------------------------------
st.header("1. Solvent data")
uploaded = st.file_uploader(
    "CSV with no header row: solvent name in the first column, one numeric property per column after that.",
    type="csv",
)
if uploaded is None:
    st.info("No file uploaded, using the example Hansen solubility parameter data.")
    uploaded = EXAMPLE_DATA

solvents = pd.read_csv(uploaded, header=None, encoding="utf-8-sig")
property_names = [f"Property {i + 1}" for i in range(solvents.shape[1] - 1)]
solvents.columns = ["Solvent"] + property_names

with st.expander(f"Preview data ({len(solvents)} solvents, {len(property_names)} properties)"):
    st.dataframe(solvents, hide_index=True)

# --- 2. Target -------------------------------------------------------------
st.header("2. Target properties")
target, tolerance = [], []
for name, col in zip(property_names, st.columns(len(property_names))):
    with col:
        st.subheader(name)
        target.append(st.number_input(
            "Target", value=round(float(solvents[name].mean()), 1), step=0.01, format="%.4f", key=f"target_{name}"
        ))
        tolerance.append(st.number_input(
            "Tolerance (±)", value=0.5, min_value=0.0001, step=0.01, format="%.4f", key=f"tol_{name}"
        ))

problem = Problem(solvents["Solvent"].tolist(), solvents[property_names].to_numpy(dtype=float), target, tolerance)


def blends_table(blends):
    return pd.DataFrame([
        {
            "Blend": " + ".join(f"{problem.names[i]} {w:.1%}" for i, w in zip(blend.indices, blend.weights) if w > 0),
            **dict(zip(property_names, blend.properties)),
            "Loss": blend.loss,
            "In tolerance": blend.in_tolerance,
        }
        for blend in blends
    ]).round(3)


def show_combinations(title, result):
    st.subheader(title)
    if result.within_tolerance:
        st.success(f"{len(result.within_tolerance)} blends within tolerance (best first).")
        st.dataframe(blends_table(result.within_tolerance), hide_index=True)
    else:
        st.info("No blends within tolerance.")
    if result.closest is not None:
        st.write("Closest blend (may be outside tolerance):")
        st.dataframe(blends_table([result.closest]), hide_index=True)


# --- 3. Results ------------------------------------------------------------
st.header("3. Results")

st.write("The optimal blend is always found. Also search for:")
want_pairs = st.checkbox("Two-solvent blends (fast)")
want_triples = st.checkbox("Three-solvent blends (can take a few minutes)")

# Results only show for the inputs that "Find blends" was last clicked with, so editing them clears the page
request = (tuple(target), tuple(tolerance), uploaded.name)
if st.button("Find blends", type="primary"):
    st.session_state["request"] = request
if st.session_state.get("request") != request:
    st.stop()

feasible = is_feasible(problem)
if feasible:
    st.success("A blend within tolerance exists.")
else:
    st.warning("No blend can match every target within tolerance. Widen the tolerances above, or find the closest blend anyway.")
    if st.button("Find the closest blend anyway"):
        st.session_state["accept_infeasible"] = request
    if st.session_state.get("accept_infeasible") != request:
        st.stop()

st.subheader(f"Optimal blend (up to {problem.n_properties + 1} solvents)")
st.dataframe(blends_table([find_optimal_blend(problem, enforce_box=feasible)]), hide_index=True)

if want_pairs or want_triples:  # the triple search needs the pairs, which are quick
    pairs = find_pair_blends(problem)
if want_pairs:
    show_combinations("Two-solvent blends", pairs)
if want_triples:
    with st.spinner("Searching three-solvent blends, this can take a few minutes…"):
        triples = find_triple_blends(problem, pairs)
    show_combinations("Three-solvent blends", triples)
