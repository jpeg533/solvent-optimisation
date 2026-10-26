"""Tests for convex_optimisation.py.

Tests marked ``xfail`` describe the behaviour we want but the current code does
not yet have (known bugs). They run with ``xfail_strict = true``, so once a bug
is fixed the test starts passing, pytest reports it as XPASS(strict) and fails,
and the marker should be removed. ``raises=`` pins the exception the current
code produces, so any *other* failure is still reported as a real error.
"""
import itertools
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import HSP_SOLVENTS, REFERENCE_RESULTS
from convex_optimisation import get_weights, objective_func, solvent_optimisation

MODULE_PATH = Path(__file__).parents[1] / "convex_optimisation.py"


def numeric(df):
    """Proportion and difference columns as a float array."""
    return df.drop(columns="SolventSystem").astype(float).to_numpy()


def load_properties(path=HSP_SOLVENTS):
    return pd.read_csv(path, header=None, index_col=0)


# ---------------------------------------------------------------------------
# objective_func
# ---------------------------------------------------------------------------

class TestObjectiveFunc:
    def test_zero_when_blend_matches_target(self):
        mat = np.array([[10.0, 0.0], [20.0, 10.0]])
        assert objective_func(np.array([0.5, 0.5]), mat, np.array([15.0, 5.0]), np.ones(2)) == 0

    def test_weighted_sum_of_squared_differences(self):
        mat = np.array([[0.0, 0.0], [2.0, 2.0]])
        # blend = (1, 1), diff = (1, 1) -> 1*1 + 2*1
        assert objective_func(np.array([0.5, 0.5]), mat, np.zeros(2), np.array([1.0, 2.0])) == 3

    def test_zero_weight_ignores_property(self):
        mat = np.array([[0.0, 100.0]])
        assert objective_func(np.array([1.0]), mat, np.zeros(2), np.array([1.0, 0.0])) == 0


# ---------------------------------------------------------------------------
# get_weights
# ---------------------------------------------------------------------------

class TestGetWeights:
    def test_unit_norm(self):
        assert np.linalg.norm(get_weights(np.array([0.2, 0.1, 0.1]))) == pytest.approx(1)

    def test_inversely_proportional_to_tolerance(self):
        w = get_weights(np.array([1.0, 2.0, 4.0]))
        assert w[0] / w[1] == pytest.approx(2)
        assert w[1] / w[2] == pytest.approx(2)

    def test_equal_tolerances_give_equal_weights(self):
        np.testing.assert_allclose(get_weights(np.full(4, 0.3)), np.full(4, 0.5))

    def test_scale_invariant(self):
        t = np.array([0.2, 0.1, 0.5])
        np.testing.assert_allclose(get_weights(t), get_weights(100 * t))

    def test_zero_tolerance_gives_nan(self):
        with pytest.warns(RuntimeWarning):
            w = get_weights(np.array([0.0, 1.0]))
        assert np.isnan(w).any()


# ---------------------------------------------------------------------------
# solvent_optimisation: results
# ---------------------------------------------------------------------------

class TestSolventOptimisationResults:
    def test_exact_two_solvent_blend(self, basic_csv):
        result = solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)
        assert list(result.columns) == [
            "SolventSystem",
            "ProportionSolvent1", "ProportionSolvent2",
            "DifferenceProperty1", "DifferenceProperty2", "DifferenceProperty3",
        ]
        assert result["SolventSystem"].tolist() == ["A/B"]
        np.testing.assert_allclose(numeric(result)[0], [0.5, 0.5, 0, 0, 0], atol=1e-6)

    def test_uneven_proportions(self, write_csv):
        path = write_csv("A,10,0\nB,20,10\n")
        result = solvent_optimisation(path, np.array([12.0, 2.0]), np.full(2, 0.01), 2)
        np.testing.assert_allclose(numeric(result)[0, :2], [0.8, 0.2], atol=1e-4)

    def test_single_property(self, write_csv):
        path = write_csv("A,10\nB,20\n")
        result = solvent_optimisation(path, np.array([12.0]), np.array([0.01]), 2)
        assert list(result.columns) == [
            "SolventSystem", "ProportionSolvent1", "ProportionSolvent2", "DifferenceProperty1",
        ]
        np.testing.assert_allclose(numeric(result)[0, :2], [0.8, 0.2], atol=1e-4)

    def test_exact_three_solvent_blend(self, write_csv):
        path = write_csv("A,10,0,0\nB,0,10,0\nC,0,0,10\n")
        result = solvent_optimisation(path, np.array([5.0, 3.0, 2.0]), np.full(3, 0.01), 3)
        assert result["SolventSystem"].tolist() == ["A/B/C"]
        np.testing.assert_allclose(numeric(result)[0, :3], [0.5, 0.3, 0.2], atol=1e-4)

    def test_single_solvent_mode_returns_matching_solvents(self, basic_csv):
        result = solvent_optimisation(basic_csv, np.array([12.0, 2.0, 0.0]), np.array([10.0, 10.0, 1.0]), 1)
        assert result["SolventSystem"].tolist() == ["A", "B"]
        np.testing.assert_allclose(numeric(result)[:, 0], [1.0, 1.0])

    def test_excludes_combinations_outside_tolerance(self, basic_csv):
        result = solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)
        assert "A/C" not in result["SolventSystem"].tolist()
        assert "B/C" not in result["SolventSystem"].tolist()

    def test_difference_equal_to_tolerance_is_included(self, write_csv):
        path = write_csv("A,10.5,0,0\n")
        result = solvent_optimisation(path, np.array([10.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.5]), 1)
        assert result["SolventSystem"].tolist() == ["A"]

    def test_all_solvents_in_one_blend(self, basic_csv):
        result = solvent_optimisation(basic_csv, np.array([10.0, 0.0, 50 / 3]), np.full(3, 5.0), 3)
        assert result["SolventSystem"].tolist() == ["A/B/C"]

    def test_target_outside_mixable_range_uses_pure_solvent(self, write_csv):
        # The best blend of A (10) and B (20) for a target of 9 is pure A.
        path = write_csv("A,10\nB,20\n")
        result = solvent_optimisation(path, np.array([9.0]), np.array([1.5]), 2)
        np.testing.assert_allclose(numeric(result)[0], [1.0, 0.0, 1.0], atol=1e-6)

    def test_tighter_tolerance_pulls_blend_towards_that_property(self, write_csv):
        # A blend of A (0, 0) and B (10, 10) cannot hit (5, 0); the weights decide the compromise.
        path = write_csv("A,0,0\nB,10,10\n")
        target = np.array([5.0, 0.0])
        equal = solvent_optimisation(path, target, np.array([10.0, 10.0]), 2)
        tight = solvent_optimisation(path, target, np.array([10.0, 1.0]), 2)
        assert numeric(equal)[0, 1] == pytest.approx(0.25, abs=1e-4)
        assert numeric(tight)[0, 1] == pytest.approx(1 / 22, abs=1e-4)

    def test_rows_follow_csv_order(self, write_csv):
        path = write_csv("A,10\nB,11\nC,12\n")
        result = solvent_optimisation(path, np.array([11.0]), np.array([5.0]), 2)
        assert result["SolventSystem"].tolist() == ["A/B", "A/C", "B/C"]

    def test_integer_data_and_inputs(self, write_csv):
        path = write_csv("A,10,0,0\nB,20,10,0\n")
        result = solvent_optimisation(path, np.array([15, 5, 0]), np.array([1, 1, 1]), 2)
        assert result["SolventSystem"].tolist() == ["A/B"]

    def test_utf8_byte_order_mark_is_stripped(self, write_csv):
        path = write_csv("﻿A,10,0,0\nB,20,10,0\n")
        result = solvent_optimisation(path, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)
        assert result["SolventSystem"].tolist() == ["A/B"]

    def test_duplicate_solvents_are_paired_with_each_other(self, write_csv):
        path = write_csv("A,10,0,0\nA,10,0,0\n")
        result = solvent_optimisation(path, np.array([10.0, 0.0, 0.0]), np.full(3, 0.1), 2)
        assert result["SolventSystem"].tolist() == ["A/A"]


# ---------------------------------------------------------------------------
# solvent_optimisation: real HSP data
# ---------------------------------------------------------------------------

class TestRealData:
    TARGET = np.array([17.3, 11.1, 4.9])

    def test_known_result_for_script_defaults(self):
        result = solvent_optimisation(str(HSP_SOLVENTS), self.TARGET, np.array([0.2, 0.1, 0.1]), 2)
        assert result["SolventSystem"].tolist() == [
            "gamma-Butyrolactone (GBL)/Heptane",
            "n-Propyl Propanoate/Propylene Carbonate",
        ]
        np.testing.assert_allclose(numeric(result)[:, :2], [[0.6684, 0.3316], [0.5582, 0.4418]], atol=1e-3)

    def test_rows_are_valid_and_within_tolerance(self):
        tolerance = np.array([0.5, 0.3, 0.3])
        result = solvent_optimisation(str(HSP_SOLVENTS), self.TARGET, tolerance, 2)
        props = load_properties()
        assert len(result) > 0
        for _, row in result.iterrows():
            x = np.array([row.ProportionSolvent1, row.ProportionSolvent2], dtype=float)
            diff = np.array([row.DifferenceProperty1, row.DifferenceProperty2, row.DifferenceProperty3], dtype=float)
            assert np.all((x >= -1e-9) & (x <= 1 + 1e-9))
            assert x.sum() == pytest.approx(1)
            assert np.all(np.abs(diff) <= tolerance)
            blend = x @ props.loc[row.SolventSystem.split("/")].to_numpy(float)
            np.testing.assert_allclose(diff, blend - self.TARGET, atol=1e-9)

    def test_matches_brute_force_optimum(self, write_csv):
        props = load_properties().iloc[:8]
        path = write_csv(props.to_csv(header=False))
        tolerance = np.array([0.5, 0.3, 0.3])
        weights = get_weights(tolerance)
        result = solvent_optimisation(path, self.TARGET, np.full(3, 1e6), 2)
        assert len(result) == len(list(itertools.combinations(range(8), 2)))

        # Re-run with the real weights, one pair at a time, and compare against a fine grid search.
        t = np.linspace(0, 1, 100_001)
        for a, b in itertools.combinations(props.index, 2):
            mat = props.loc[[a, b]].to_numpy(float)
            pair_path = write_csv(props.loc[[a, b]].to_csv(header=False), name="pair.csv")
            # A huge tolerance on every property would change the weights, so scale the real tolerance up.
            row = solvent_optimisation(pair_path, self.TARGET, tolerance * 1e6, 2).iloc[0]
            x = np.array([row.ProportionSolvent1, row.ProportionSolvent2], dtype=float)
            grid = np.stack([t, 1 - t], axis=1) @ mat - self.TARGET
            grid_best = np.min(np.sum(weights * grid**2, axis=1))
            assert objective_func(x, mat, self.TARGET, weights) <= grid_best + 1e-6

    def test_at_least_as_good_as_reference_results(self, write_csv):
        """results_reference.csv came from an earlier version of the code; the current solver must fit at least as well."""
        props = load_properties()
        reference = pd.read_csv(REFERENCE_RESULTS)
        weights = get_weights(np.array([0.5, 0.3, 0.3]))
        for _, ref in reference.iterrows():
            names = ref.SolventSystem.split("/")
            mat = props.loc[names].to_numpy(float)
            pair_path = write_csv(props.loc[names].to_csv(header=False), name="pair.csv")
            row = solvent_optimisation(pair_path, self.TARGET, np.array([0.5, 0.3, 0.3]) * 1e6, 2).iloc[0]
            x = np.array([row.ProportionSolvent1, row.ProportionSolvent2], dtype=float)
            x_ref = ref[["ProportionSolvent1", "ProportionSolvent2"]].to_numpy(float)
            assert objective_func(x, mat, self.TARGET, weights) <= objective_func(x_ref, mat, self.TARGET, weights) + 1e-6


# ---------------------------------------------------------------------------
# solvent_optimisation: invalid input (current behaviour)
# ---------------------------------------------------------------------------

class TestInvalidInput:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            solvent_optimisation(str(tmp_path / "missing.csv"), np.zeros(3), np.ones(3), 2)

    def test_empty_file(self, write_csv):
        with pytest.raises(pd.errors.EmptyDataError):
            solvent_optimisation(write_csv(""), np.zeros(3), np.ones(3), 2)

    def test_target_length_does_not_match_data(self, basic_csv):
        with pytest.raises(ValueError):
            solvent_optimisation(basic_csv, np.array([15.0, 5.0]), np.array([0.1, 0.1]), 2)

    def test_tolerance_length_does_not_match_target(self, basic_csv):
        with pytest.raises(ValueError):
            solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.array([0.1, 0.1]), 2)

    def test_negative_number_of_solvents(self, basic_csv):
        with pytest.raises(ValueError):
            solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), -1)


# ---------------------------------------------------------------------------
# Known bugs: desired behaviour (xfail until fixed)
# ---------------------------------------------------------------------------

class TestKnownBugs:
    @pytest.mark.xfail(raises=UnboundLocalError, reason="'solutions' is never assigned when nothing matches")
    def test_no_solutions_returns_empty_dataframe(self, basic_csv, capsys):
        result = solvent_optimisation(basic_csv, np.array([100.0, 100.0, 100.0]), np.full(3, 0.1), 2)
        assert result.empty
        assert "ProportionSolvent2" in result.columns

    @pytest.mark.xfail(raises=UnboundLocalError, reason="no validation; falls through to the no-solutions bug")
    def test_more_solvents_than_available_is_rejected(self, basic_csv):
        with pytest.raises(ValueError):
            solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 4)

    @pytest.mark.xfail(raises=ZeroDivisionError, reason="no validation; x0 = 1/m divides by zero")
    def test_zero_solvents_is_rejected(self, basic_csv):
        with pytest.raises(ValueError):
            solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 0)

    @pytest.mark.xfail(raises=UnboundLocalError, reason="zero tolerance gives NaN weights, so the optimiser never moves")
    def test_zero_tolerance_is_rejected(self, write_csv):
        path = write_csv("A,10,0\nB,20,10\n")
        with pytest.raises(ValueError):
            solvent_optimisation(path, np.array([12.0, 2.0]), np.array([0.0, 1.0]), 2)

    @pytest.mark.xfail(raises=UnboundLocalError, reason="negative tolerance can never be met")
    def test_negative_tolerance_is_rejected(self, basic_csv):
        with pytest.raises(ValueError):
            solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.array([-0.1, 0.1, 0.1]), 2)

    @pytest.mark.xfail(raises=TypeError, reason="text in a property column reaches the matrix multiply")
    def test_non_numeric_property_is_rejected(self, write_csv):
        path = write_csv("A,10,x,0\nB,20,10,0\n")
        with pytest.raises(ValueError):
            solvent_optimisation(path, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)

    @pytest.mark.xfail(raises=UnboundLocalError, reason="NaN properties silently fail the tolerance check")
    def test_missing_property_value_is_rejected(self, write_csv):
        path = write_csv("A,10,,0\nB,20,10,0\n")
        with pytest.raises(ValueError):
            solvent_optimisation(path, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)

    @pytest.mark.xfail(raises=TypeError, reason="header row is read as a solvent with text properties")
    def test_csv_with_header_row(self, write_csv):
        path = write_csv("Name,dD,dP,dH\nA,10,0,0\nB,20,10,0\n")
        result = solvent_optimisation(path, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)
        assert result["SolventSystem"].tolist() == ["A/B"]

    @pytest.mark.xfail(raises=TypeError, reason="get_weights divides by the tolerance directly")
    def test_accepts_lists(self, basic_csv):
        result = solvent_optimisation(basic_csv, [15.0, 5.0, 0.0], [0.1, 0.1, 0.1], 2)
        assert result["SolventSystem"].tolist() == ["A/B"]

    @pytest.mark.xfail(raises=AssertionError, reason="names and numbers share one array, so columns are object dtype")
    def test_result_columns_are_numeric(self, basic_csv):
        result = solvent_optimisation(basic_csv, np.array([15.0, 5.0, 0.0]), np.full(3, 0.1), 2)
        assert all(pd.api.types.is_float_dtype(result[c]) for c in result.columns[1:])

    @pytest.mark.xfail(
        sys.platform != "win32",
        raises=FileNotFoundError,
        reason="script uses a Windows-only path 'Solvents\\HSP_Solvents.csv'",
    )
    def test_script_entry_point_runs(self, tmp_path, monkeypatch):
        (tmp_path / "Solvents").mkdir()
        shutil.copy(HSP_SOLVENTS, tmp_path / "Solvents" / "HSP_Solvents.csv")
        monkeypatch.chdir(tmp_path)
        runpy.run_path(str(MODULE_PATH), run_name="__main__")
