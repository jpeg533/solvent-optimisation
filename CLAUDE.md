# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Streamlit app that finds solvent blends (convex combinations of solvents) whose blended properties (e.g. Hansen solubility parameters) match a target within per-property tolerances. Math background is in `docs/theory.md` (and `docs/claude_theory.md` for the sharper Carathéodory bound when the target is outside the convex hull).

## Commands

Uses `uv` (Python >=3.12, deps in `pyproject.toml`/`uv.lock`; the project is an app, not a package).

- Run the app: `uv run streamlit run streamlit_app.py`
- Run tests: `uv run pytest`; single test: `uv run pytest tests/test_x.py::TestClass::test_name`
- Coverage: `uv run coverage run -m pytest` (config uses `core = "sysmon"` to avoid a segfault on Python 3.14)
- No linter is configured.

## Architecture

Three entry points share the same two source files at the repo root:

- `blend_search.py` — all optimisation logic, no UI. Pure numpy/scipy.
- `streamlit_app.py` — UI. Reads a headerless CSV (name in column 1, numeric properties after; defaults to `tests/data/hsp_solvents.csv`), takes target/tolerance per property, calls the `blend_search` public API, and renders tables. Results are gated by `st.session_state["request"]` so editing inputs clears them; infeasible targets require an explicit "closest blend anyway" click.
- `stlite/index.html` — runs the same two `.py` files in the browser via stlite/Pyodide, fetching them from the repo root (`../streamlit_app.py`). If you add a module or dependency, update the `files`/`requirements` lists there too. Must be served over HTTP (`python3 -m http.server`), see `stlite/README.md`.
- `Run Solvent Optimiser.bat` / `.command` — double-click launchers for non-technical users; they download `uv` into a local `.runtime/` and run `uv run --frozen --no-dev streamlit run streamlit_app.py`. Keep the app runnable with `--no-dev` and a frozen lockfile.

### blend_search.py design

- `Problem` divides solvents and target by the tolerance, so the tolerance box becomes `|residual| <= 1` in every property and loss = squared scaled distance. All solvers work in this scaled space; `Blend.properties` is converted back to original units.
- Public API: `is_feasible` (LP over the simplex, HiGHS, for "any blend inside the box"), `find_optimal_blend` (SLSQP QP over the simplex, optionally with box constraints, then `_reduce_support` Carathéodory reduction to ≤ n_properties+1 solvents), `find_pair_blends` (vectorised closed form over all pairs), `find_triple_blends` (enumerates all triples; prunes with a bounding-box loss bound, skips triples containing an already-feasible pair, and requires all three solvents to be used).
- `find_triple_blends` takes the `ComboResult` from `find_pair_blends`, so pairs must be computed first. It is slow (minutes) on the example data; the UI warns about this and in stlite it blocks the worker.
- Numerical constants `WEIGHT_EPS` and `BOX_SLACK` define "zero weight" and "inside the box"; SLSQP has multiple start fallbacks and a loss normalisation — preserve these when editing `_solve_qp`.

## Known state

- `tests/test_convex_optimisation.py` is stale: it imports `convex_optimisation` (`get_weights`, `objective_func`, `solvent_optimisation`), a module that no longer exists, so the suite fails at collection. `blend_search.py` has no tests yet. `tests/data/results_reference.csv` belongs to the old module. Tests use `xfail_strict = true`.
- `todo.txt` (git-ignored) holds the owner's roadmap (docs, Carathéodory reduction for triples, CLI/API, Docker, hosting). The owner only wants to review `blend_search.py` logic and how the app uses it.
