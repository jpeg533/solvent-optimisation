# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Streamlit app that finds solvent blends (convex combinations of solvents) whose Hansen solubility parameters (δD, δP, δH) are as close as possible to a target. Math background is in `docs/theory.md`.

## Commands

Uses `uv` (Python >=3.12, deps in `pyproject.toml`/`uv.lock`; the project is an app, not a package).

- Run the app: `uv run streamlit run streamlit_app.py`
- There are currently no tests and no linter. To check the app headlessly, use `streamlit.testing.v1.AppTest`.

## Architecture

Three source files at the repo root, each depending only on the ones below it:

- `streamlit_app.py` — UI only.
- `blend_search.py` — `Problem`, `Blend` and the public search functions.
- `solvers.py` — LP, QP, closed-form pair and Carathéodory routines on plain arrays. Knows nothing about `Problem` or `Blend`.

`example_data/hsp_solvents.csv` holds 20 solvents and is used when no file is uploaded. Input CSVs have no header row and four columns: name, δD, δP, δH.

### Scaled space (blend_search.py and solvers.py)

- `Problem` takes exactly 3 properties and divides solvents and target by the tolerance. The tolerance box is then `|residual| <= 1` in every property, and loss = squared scaled distance.
- All solvers work on this scaled data, so they take no tolerance argument and the box half-width is always 1. `Blend.properties` and `R_a` are in original units.
- `Blend.in_tolerance` is `max(|scaled residual|) <= 1 + BOX_SLACK`.

### Public API (blend_search.py)

| Function | Returns |
|---|---|
| `find_hull_blend` | a `Blend` hitting the target exactly, or `None` if it is outside the convex hull |
| `find_optimal` | the lowest-loss `Blend` |
| `find_optimal_box` | the lowest-loss `Blend` within tolerance, or `None` |
| `find_single_blends` | every solvent on its own |
| `find_pair_blends` | the best blend of every pair |
| `find_pair_blends_box` | the best within-tolerance blend of every pair that can reach the box |
| `find_triple_blends(problem, boxed=False)` | `(blends, box_blends)`; `box_blends` is `None` unless `boxed` |

- Lists are sorted by loss, lowest first.
- Pair and triple results include blends where a solvent has zero weight. The functions don't filter these out.
- The first three functions apply `reduce_support`, leaving at most 4 solvents. A closest blend outside the hull should need at most 3; this is not explicitly enforced.
- `find_triple_blends` solves a QP for every triple, so it is slow on large data (86 solvents: about 2 minutes unboxed, 5 minutes boxed).

### Numerics (solvers.py)

- `WEIGHT_EPS` defines "zero weight" and `BOX_SLACK` the tolerance on "inside the box".
- SLSQP normalises the loss, and the boxed solve has fallback starting points. Preserve both when editing the QP code.
- `optimal_pairs_box` widens the box by `BOX_SLACK / 2`, so touching pairs aren't lost to rounding and clipped blends still pass the `in_tolerance` check.

### UI (streamlit_app.py)

- Vanilla mode hides the tolerance and fixes it at `RA_TOLERANCE = (0.5, 1, 1)`, which makes loss equal `R_a²`. Advanced mode (a toggle) makes it editable, shows loss and "Within tolerance", and adds a within-tolerance filter and a choice of sorting by loss or Ra.
- The optimal blend is shown first: the exact blend if there is one, otherwise the closest. In advanced mode, if the closest is outside tolerance, the closest within-tolerance blend is shown too, when it exists.
- Single, pair and triple searches each have a button and show the top `TOP_N`, with a "Show all results" toggle that expands in place.
- Pair and triple lists leave out blends with any share below `MIN_SHARE`. In advanced mode a combination has a second row for its within-tolerance blend if its unboxed optimum is outside tolerance.
- Results are gated by `st.session_state["request"]`, so editing the data, target, tolerance or mode clears them.
- Searches are cached with `st.cache_data`, so filtering and sorting don't recompute them.
- Streamlit drops the state of widgets that aren't rendered on a run, so avoid views that skip the input widgets. Keep the "Show all results" label constant, as changing it resets the toggle.

## Known state

- Some docstrings and comments are out of date and due to be rewritten: the `blend_search.py` module docstring shows an old API, and `_box_lp` and `solve_qp_box` mention a removed `tol` argument.
- The app is distributed only via Streamlit Community Cloud (link in `README.md`) or by cloning the repo and running `uv run streamlit run streamlit_app.py`. There are no launchers or zip downloads.
- `pyproject.toml` still has pytest and coverage settings, and `.gitattributes` still has rules for the removed launchers.
- `todo.txt` (git-ignored) holds the owner's roadmap. The owner only wants to review the solver logic and how the app uses it.
