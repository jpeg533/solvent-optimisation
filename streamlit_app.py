"""Proof-of-concept Streamlit UI for the solvent optimiser.

Run with:  streamlit run streamlit_app.py
"""
import io
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from convex_optimisation import solvent_optimisation

EXAMPLE_DATA = Path(__file__).parent / "tests" / "data" / "hsp_solvents.csv"
SLOW_RUN_COMBINATIONS = 20_000

st.set_page_config(page_title="Solvent Optimiser", layout="wide")
st.title("Solvent Optimiser")
st.caption("Find solvent blends whose combined properties match a target.")

# --- 1. Data ---------------------------------------------------------------
st.header("1. Solvent data")
uploaded = st.file_uploader(
    "CSV with no header row: solvent name in the first column, one numeric property per column after that.",
    type="csv",
)
use_example = st.checkbox("Use example Hansen solubility parameter data", value=uploaded is None)

if uploaded is not None and not use_example:
    csv_bytes = uploaded.getvalue()
elif use_example:
    csv_bytes = EXAMPLE_DATA.read_bytes()
else:
    st.info("Upload a CSV file or tick the example data box to continue.")
    st.stop()

try:
    solvents = pd.read_csv(io.BytesIO(csv_bytes), header=None)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

n_properties = solvents.shape[1] - 1
property_names = [f"Property {i + 1}" for i in range(n_properties)]
solvents.columns = ["Solvent"] + property_names

if n_properties < 1:
    st.error("The file needs a name column plus at least one property column.")
    st.stop()

st.write(f"{len(solvents)} solvents, {n_properties} properties")
with st.expander("Preview data"):
    st.dataframe(solvents, hide_index=True)

# --- 2. Target -------------------------------------------------------------
st.header("2. Target properties")
target, tolerance = [], []
for name, col in zip(property_names, st.columns(n_properties)):
    with col:
        st.subheader(name)
        default = float(pd.to_numeric(solvents[name], errors="coerce").mean())
        target.append(st.number_input("Target", value=round(default, 1), key=f"target_{name}"))
        tolerance.append(st.number_input("Tolerance (±)", value=0.5, min_value=0.0, key=f"tol_{name}"))

no_of_solvents = st.radio("Solvents per blend", [1, 2, 3], index=1, horizontal=True)
n_combinations = comb(len(solvents), no_of_solvents)
st.write(f"{n_combinations:,} combinations to check.")
if n_combinations > SLOW_RUN_COMBINATIONS:
    st.warning("This may take several minutes with the current solver.")

# --- 3. Results ------------------------------------------------------------
st.header("3. Results")
if st.button("Find blends", type="primary"):
    if min(tolerance) <= 0:
        st.error("Every tolerance must be greater than zero.")
        st.stop()
    with st.spinner("Optimising…"):
        try:
            result = solvent_optimisation(
                io.BytesIO(csv_bytes), np.array(target), np.array(tolerance), no_of_solvents
            )
        except UnboundLocalError:
            # The current solver raises this instead of returning an empty table when nothing matches.
            result = pd.DataFrame()
        except Exception as exc:
            st.error(f"The optimisation failed: {exc}")
            st.stop()
    st.session_state["result"] = result

result = st.session_state.get("result")
if result is not None:
    if result.empty:
        st.info("No blends found within tolerance. Try wider tolerances or more solvents per blend.")
    else:
        numeric_cols = result.columns[1:]
        result = result.astype({c: float for c in numeric_cols})
        st.success(f"{len(result)} blends found.")
        st.dataframe(result.round(3), hide_index=True)
        st.download_button(
            "Download results as CSV",
            result.to_csv(index=False).encode("utf-8"),
            file_name="solvent_blends.csv",
            mime="text/csv",
        )
