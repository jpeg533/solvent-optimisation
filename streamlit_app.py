"""Streamlit UI for the solvent optimiser.

Run with:  streamlit run streamlit_app.py
"""
from math import comb
from pathlib import Path

import pandas as pd
import streamlit as st

from blend_search import (
    Problem,
    find_hull_blend,
    find_optimal,
    find_optimal_box,
    find_pair_blends,
    find_pair_blends_box,
    find_single_blends,
    find_triple_blends,
)

EXAMPLE_DATA = Path(__file__).parent / "example_data" / "hsp_solvents.csv"
THEORY = Path(__file__).parent / "docs" / "theory.md"
PROPERTIES = ["δD", "δP", "δH"]
# Markdown (LaTeX) versions of the symbols, for labels and messages
SYMBOLS = {"δD": r"$\delta_\mathrm{D}$", "δP": r"$\delta_\mathrm{P}$", "δH": r"$\delta_\mathrm{H}$", "Ra": r"$R_\mathrm{a}$"}
COLUMNS_TEXT = ", ".join(SYMBOLS[name] for name in PROPERTIES)
# Table headers are plain text, so they spell out the subscripts
HEADERS = {"δD": "delta_D", "δP": "delta_P", "δH": "delta_H", "Ra": "R_a"}
# The loss is the squared tolerance-scaled distance, so these tolerances make it equal to Ra²
RA_TOLERANCE = (0.5, 1.0, 1.0)
TOP_N = 10
MIN_SHARE = 0.0005  # smaller shares display as 0.0%, so the solvent counts as unused


def blends_table(problem, blends):
    return pd.DataFrame(
        [
            {
                "Blend": " + ".join(
                    f"{problem.names[i]} {w:.1%}" for i, w in zip(blend.indices, blend.weights) if w >= MIN_SHARE
                ),
                **dict(zip(PROPERTIES, blend.properties)),
                "Ra": blend.R_a,
                "Loss": blend.loss,
                "Within tolerance": blend.in_tolerance,
            }
            for blend in blends
        ],
        columns=["Blend", *PROPERTIES, "Ra", "Loss", "Within tolerance"],
    )


def show_table(table, advanced, **kwargs):
    """Show a blends table. Loss and tolerance only mean something to the user in advanced mode."""
    name = "Solvent" if "Solvent" in table else "Blend"
    columns = [name, *PROPERTIES, "Ra"] + (["Loss", "Within tolerance"] if advanced else [])
    formats = {
        name: st.column_config.NumberColumn(HEADERS.get(name), format="%.3f") for name in [*PROPERTIES, "Ra", "Loss"]
    }
    st.dataframe(table[columns], hide_index=True, column_config=formats, **kwargs)


def show_optimal(problem, advanced):
    exact = find_hull_blend(problem)
    if exact is not None:
        st.success("The target can be matched exactly by this blend.")
        show_table(blends_table(problem, [exact]), advanced)
        return

    closest = find_optimal(problem)
    if not advanced:
        st.info(f"The target can't be matched exactly. This blend is the closest possible (lowest {SYMBOLS['Ra']}).")
        show_table(blends_table(problem, [closest]), advanced)
        return

    if closest.in_tolerance:
        st.success("The target can't be matched exactly, but the closest blend (lowest loss) is within tolerance.")
        show_table(blends_table(problem, [closest]), advanced)
        return

    closest_within = find_optimal_box(problem)
    if closest_within is None:
        st.warning("No blend is within tolerance. This is the closest blend (lowest loss).")
        show_table(blends_table(problem, [closest]), advanced)
        return

    st.success("The target can't be matched exactly, but some blends are within tolerance.")
    st.write("Closest blend within tolerance:")
    show_table(blends_table(problem, [closest_within]), advanced)
    st.write("Closest blend overall (lowest loss, outside tolerance):")
    show_table(blends_table(problem, [closest]), advanced)


# Cached so that filtering, sorting and expanding the results don't repeat the search
@st.cache_data(max_entries=6, show_spinner=False)
def search_blends(names, matrix, target, tolerance, size, include_boxed):
    """Table of every single solvent, or every blend that uses all of `size` solvents.

    With include_boxed, a combination whose optimum is outside tolerance gets a second row for its
    best blend within tolerance, if it has one.
    """
    problem = Problem(list(names), matrix, target, tolerance)
    boxed = []
    if size == 1:
        blends = find_single_blends(problem)
    elif size == 2:
        blends = find_pair_blends(problem)
        if include_boxed:
            boxed = find_pair_blends_box(problem)
    else:
        blends, boxed = find_triple_blends(problem, boxed=include_boxed)
    # The boxed blend repeats the unboxed one when that is already within tolerance
    already_within = {blend.indices for blend in blends if blend.in_tolerance}
    extra = [blend for blend in boxed or [] if blend.indices not in already_within]
    # A blend with an unused solvent is really a smaller blend, so leave it out
    table = blends_table(problem, [blend for blend in blends + extra if blend.weights.min() >= MIN_SHARE])
    if size == 1:
        table["Blend"] = table["Blend"].str.removesuffix(" 100.0%")
        table = table.rename(columns={"Blend": "Solvent"})
    return table


def show_search(problem, size, title, button_label, advanced):
    st.subheader(title)
    wanted = f"search_{size}"
    if size == 3:
        st.caption(
            f"There are {comb(problem.n_solvents, size):,} sets of three solvents, "
            "so this search can take a few minutes."
        )
    if st.button(button_label, key=f"button_{size}", disabled=problem.n_solvents < size):
        st.session_state[wanted] = True
    if not st.session_state.get(wanted):
        return

    with st.spinner("Searching…"):
        table = search_blends(
            tuple(problem.names), problem.solvent_matrix, tuple(problem.target), tuple(problem.tolerance),
            size, advanced,
        )
    if size > 1:
        st.caption("Only blends that use every solvent are listed.")

    sort_by = "Ra"
    if advanced:
        if st.toggle("Only show results within tolerance", key=f"within_{size}"):
            table = table[table["Within tolerance"]]
        sort_by = st.radio(
            "Sort by (lowest first)", ["Loss", "Ra"], format_func=lambda option: SYMBOLS.get(option, option),
            horizontal=True, key=f"sort_{size}",
        )

    if table.empty:
        st.info("No results to show.")
        return
    table = table.sort_values(sort_by, kind="stable")

    # The label has no count in it, as a changing label would reset the toggle
    show_all = len(table) > TOP_N and st.toggle("Show all results", key=f"show_all_{size}")
    if show_all:
        st.caption(f"All {len(table):,} results. Switch off \"Show all results\" to return to the top {TOP_N}.")
        show_table(table, advanced, height=600)
    else:
        st.caption(f"Top {min(TOP_N, len(table))} of {len(table):,} results.")
        show_table(table.head(TOP_N), advanced)


st.set_page_config(page_title="Solvent Combinations", layout="wide")
st.title("Solvent Combinations")
st.caption("Find solvent blends whose Hansen solubility parameters match a target.")
with st.expander("Theory: the mathematics behind the search"):
    # The file's own title repeats the page title, so leave it out
    st.markdown(THEORY.read_text(encoding="utf-8").removeprefix("# Solvent Combinations\n"))

# --- 1. Data ---------------------------------------------------------------
st.header("1. Solvent data")
uploaded = st.file_uploader(
    f"CSV with no header row and four columns: solvent name, {COLUMNS_TEXT}.",
    type="csv",
)
if uploaded is None:
    st.info("No file uploaded, using the example Hansen solubility parameter data.")
    uploaded = EXAMPLE_DATA

try:
    solvents = pd.read_csv(uploaded, header=None, encoding="utf-8-sig")
except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Couldn't read the file: {error}")
    st.stop()
if solvents.shape[1] != 4:
    st.error(f"The file needs four columns (solvent name, {COLUMNS_TEXT}), but it has {solvents.shape[1]}.")
    st.stop()
solvents.columns = ["Solvent", *PROPERTIES]
solvents[PROPERTIES] = solvents[PROPERTIES].apply(pd.to_numeric, errors="coerce")
bad_rows = solvents.index[solvents.isna().any(axis=1)] + 1
if len(bad_rows):
    st.error(
        f"Missing or non-numeric values in row(s) {', '.join(map(str, bad_rows[:10]))}. "
        "Check that the file has no header row."
    )
    st.stop()
names = solvents["Solvent"].astype(str).tolist()
matrix = solvents[PROPERTIES].to_numpy(dtype=float)

with st.expander(f"Preview data ({len(solvents)} solvents)"):
    st.dataframe(solvents, hide_index=True, column_config={name: HEADERS[name] for name in PROPERTIES})

# --- 2. Target -------------------------------------------------------------
st.header("2. Target")
advanced = st.toggle("Advanced: set my own tolerances")
target, tolerance = [], []
for name, default_tolerance, column in zip(PROPERTIES, RA_TOLERANCE, st.columns(len(PROPERTIES))):
    with column:
        target.append(st.number_input(
            f"Target {SYMBOLS[name]}", value=round(float(solvents[name].mean()), 1), step=0.1, format="%.4f",
            key=f"target_{name}",
        ))
        if advanced:
            tolerance.append(st.number_input(
                f"Tolerance {SYMBOLS[name]} (±)", value=default_tolerance, min_value=0.0001, step=0.1, format="%.4f",
                key=f"tolerance_{name}",
            ))
if not advanced:
    tolerance = list(RA_TOLERANCE)

# --- 3. Results ------------------------------------------------------------
st.header("3. Results")

# Results only show for the inputs that "Find optimal blend" was last clicked with, so editing them clears the page
request = (tuple(names), matrix.tobytes(), tuple(target), tuple(tolerance), advanced)
if st.button("Find optimal blend", type="primary"):
    st.session_state["request"] = request
if st.session_state.get("request") != request:
    for key in ("request", "search_1", "search_2", "search_3"):
        st.session_state.pop(key, None)
    st.stop()

problem = Problem(names, matrix, target, tolerance)

st.subheader("Optimal blend")
if advanced:
    st.caption("Loss is the squared distance from the target, with each property measured in units of its tolerance.")
else:
    st.caption(f"{SYMBOLS['Ra']} is the Hansen distance from the target: lower is better.")
show_optimal(problem, advanced)

show_search(problem, 1, "Single solvents", "List closest single solvents", advanced)
show_search(problem, 2, "Two-solvent blends", "Find all two-solvent blends", advanced)
show_search(problem, 3, "Three-solvent blends", "Find all three-solvent blends", advanced)
