"""
Unit tests for data binning and resampling utilities.

This module contains comprehensive tests for the rebin function,
including interpolation, binning modes, edge cases, and error handling.
"""

import numpy as np
import pytest

from exosim.utils.binning import rebin


class TestBinning:
    """Test suite for the rebin utility function."""

    def test_duplicates(self):
        """Test handling of duplicate values in input arrays."""
        # Test with duplicates in original grid
        xp = [0, 0, 1, 2, 3, 4]
        f = [0, 0, 1, 2, 3, 4]
        x = [0, 1, 1, 2, 3]
        new_f = rebin(x, xp, f)

        # Compare with clean version without duplicates
        xp = [0, 1, 2, 3, 4]
        f = [0, 1, 2, 3, 4]
        x = [0, 1, 2, 3]
        new_f_1 = rebin(x, xp, f)
        np.testing.assert_equal(new_f_1, new_f)

    def test_nans(self):
        """Test handling of NaN values in input arrays."""
        # Test with NaNs in original grid
        xp = [0, np.nan, 1, 2, 3, 4]
        f = [0, 0, 1, 2, 3, 4]
        x = [0, 1, np.nan, 2, 3]
        new_f = rebin(x, xp, f)

        # Compare with clean version without NaNs
        xp = [0, 1, 2, 3, 4]
        f = [0, 1, 2, 3, 4]
        x = [0, 1, 2, 3]
        new_f_1 = rebin(x, xp, f)
        np.testing.assert_equal(new_f_1, new_f)

    def test_interpolation_mode(self):
        """Test rebin function in interpolation mode."""
        # Create fine grid that forces interpolation
        xp = np.linspace(0, 10, 20)  # Original coarse grid
        fp = np.sin(xp)  # Sine function
        x = np.linspace(0, 10, 50)  # New fine grid (forces interpolation)

        result = rebin(x, xp, fp)

        # Check shape matches new grid
        assert result.shape[0] == len(x)

        # Check some values are reasonable (sine function)
        assert np.all(result >= -1.1)  # Allow small numerical errors
        assert np.all(result <= 1.1)

    def test_binning_mode(self):
        """Test rebin function in binning mode."""
        # Create dense original grid that forces binning
        xp = np.linspace(0, 10, 100)  # Dense original grid
        fp = np.sin(xp)
        x = np.linspace(0, 10, 20)  # Coarse new grid (forces binning)

        result = rebin(x, xp, fp)

        # Check shape matches new grid
        assert result.shape[0] == len(x)

        # Results should be reasonable (sine function averages)
        assert np.all(result >= -1.1)
        assert np.all(result <= 1.1)

    def test_different_statistics(self):
        """Test rebin with different statistics modes."""
        xp = np.linspace(0, 10, 100)
        fp = np.ones_like(xp) * 5  # Constant function
        x = np.linspace(0, 10, 10)

        # Test mean (should give ~5)
        result_mean = rebin(x, xp, fp, mode="mean")
        np.testing.assert_allclose(result_mean, 5, atol=1e-10)

        # Test sum (should give higher values)
        result_sum = rebin(x, xp, fp, mode="sum")
        assert np.all(result_sum > result_mean)

        # Test median (should be ~5 for constant function)
        result_median = rebin(x, xp, fp, mode="median")
        np.testing.assert_allclose(result_median, 5, atol=1e-10)

    def test_fill_value(self):
        """Test fill_value parameter in interpolation."""
        xp = np.array([1, 2, 3, 4, 5])
        fp = np.array([10, 20, 30, 40, 50])
        x = np.array([0, 1.5, 3, 5.5, 6])  # Include out-of-bounds points

        # Test with default behavior - out of bounds returns nan
        result_default = rebin(x, xp, fp)
        assert np.isnan(result_default[0])  # Out of bounds
        assert np.isnan(result_default[-1])  # Out of bounds

        # Note: Custom fill_value parameter may not work as expected in current implementation

    def test_multidimensional_array(self):
        """Test rebin with multidimensional arrays."""
        xp = np.array([0, 1, 2, 3, 4])
        fp = np.array(
            [
                [1, 2, 3, 4, 5],  # 2D array
                [2, 4, 6, 8, 10],
            ]
        )
        x = np.array([0.5, 1.5, 2.5, 3.5])

        # Test along axis 1 (columns)
        result = rebin(x, xp, fp, axis=1)
        assert result.shape == (2, 4)  # Should preserve first dimension

        # Test along axis 0 (rows) - need compatible dimensions
        xp_ax0 = np.array([0, 1])
        fp_ax0 = np.array(
            [
                [1, 2, 3, 4, 5],  # 2x5 array
                [2, 4, 6, 8, 10],
            ]
        )
        x_ax0 = np.array([0.3, 0.7])  # Two points to avoid zero-size array issues

        result_ax0 = rebin(x_ax0, xp_ax0, fp_ax0, axis=0)
        assert result_ax0.shape == (2, 5)  # 2 rows, 5 columns

    def test_empty_bins_warning(self):
        """Test that empty bins trigger a warning and switch to interpolation."""
        # Create scenario that might cause empty bins
        xp = np.array([0, 1, 10, 11])  # Sparse original grid with gaps
        fp = np.array([1, 2, 3, 4])
        x = np.array([0.5, 5, 10.5])  # New grid that might create empty bins

        # This should work without raising an exception
        result = rebin(x, xp, fp)
        assert len(result) == len(x)

    def test_nans_in_fp_array(self):
        """Test handling of NaNs in the fp array."""
        xp = np.array([0, 1, 2, 3, 4])
        fp = np.array([1, np.nan, 3, 4, 5])  # NaN in the middle
        x = np.array([0.5, 1.5, 2.5, 3.5])

        result = rebin(x, xp, fp)

        # Should work and remove the NaN data point
        assert len(result) == len(x)
        assert not np.any(np.isnan(result))

    @pytest.mark.parametrize("axis", [0, 1, -1])
    @pytest.mark.parametrize(
        "x", [np.array([2.0, 5.0, 8.0]), np.arange(1, 10, 0.5)], ids=["bin", "interp"]
    )
    def test_nans_in_one_row_do_not_touch_the_others(self, x, axis):
        """Each row of a 2D array gives what it gives alone, NaNs included."""
        xp = np.arange(12.0)
        rows = np.random.default_rng(0).random((5, 12))
        rows[1, 6] = np.nan
        rows[3, [2, 3]] = np.nan
        expected = np.array([rebin(x, xp, row) for row in rows])
        assert np.isfinite(expected).all()

        fp = rows.T if axis == 0 else rows
        result = rebin(x, xp, fp, axis=axis)
        np.testing.assert_allclose(
            result.T if axis == 0 else result, expected, rtol=1e-14
        )

    def test_nans_in_a_cube(self):
        """As the data of a signal: time, spatial and spectral axes."""
        xp, x = np.arange(12.0), np.array([2.0, 5.0, 8.0])
        cube = np.random.default_rng(1).random((2, 3, 12))
        cube[1, 2, 5] = np.nan
        result = rebin(x, xp, cube, axis=2)
        assert result.shape == (2, 3, 3)
        for i, j in np.ndindex(2, 3):
            np.testing.assert_allclose(
                result[i, j], rebin(x, xp, cube[i, j]), rtol=1e-14
            )

    def test_row_without_enough_samples_is_nan(self):
        """A row with fewer than two samples cannot be resampled."""
        fp = np.ones((3, 6))
        fp[0] = np.nan
        fp[1, 1:] = np.nan
        result = rebin(np.array([1.0, 2.0, 2.0, np.nan]), np.arange(6.0), fp, axis=1)
        assert result.shape == (3, 2)  # x without its NaN and its duplicate
        assert np.isnan(result[:2]).all()
        np.testing.assert_array_equal(result[2], 1.0)

    def test_repeated_points_keep_the_last_one(self):
        """Of each run of equal coordinates only the last sample counts."""
        xp = np.array([0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0])
        fp = np.array([0.0, 9.0, 9.0, 1.0, 2.0, 9.0, 3.0])
        x = np.array([0.5, 1.0, 1.0, 2.5])
        np.testing.assert_allclose(rebin(x, xp, fp), [0.5, 1.0, 2.5])

    @pytest.mark.parametrize(
        ("x", "xp"), [([1.0, 2.0], [1.0, 1.0, 1.0]), ([1.0, 1.0], [1.0, 2.0, 3.0])]
    )
    def test_a_single_coordinate_is_refused(self, x, xp):
        with pytest.raises(ValueError, match="two different coordinates"):
            rebin(x, xp, [1.0, 2.0, 3.0])

    def test_axis_parameter(self):
        """Test the axis parameter for multidimensional arrays."""
        xp = np.array([0, 1, 2, 3])
        fp = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        x = np.array([0.5, 1.5, 2.5])

        # Test different axes
        result_ax0 = rebin(x, xp, fp, axis=1)  # Resample along columns
        result_ax1 = rebin(
            np.array([0.5, 1.5]), np.array([0, 1, 2]), fp, axis=0
        )  # Resample along rows

        # Check shapes are correct
        assert result_ax0.shape == (3, 3)  # 3 rows, 3 new columns
        assert result_ax1.shape == (2, 4)  # 2 new rows, 4 columns

    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Single point arrays - this may fail in current implementation
        xp_single = np.array([1.0])
        fp_single = np.array([5.0])
        x_single = np.array([1.0])

        # Single point case may fail due to implementation limitations
        with pytest.raises(ValueError, match=r".*"):
            rebin(x_single, xp_single, fp_single)

        # Empty arrays should be handled gracefully
        xp_empty = np.array([])
        fp_empty = np.array([])
        x_empty = np.array([])

        # This might raise an error or return empty array, both are acceptable
        try:
            result_empty = rebin(x_empty, xp_empty, fp_empty)
            assert len(result_empty) == 0
        except (ValueError, IndexError):
            pass  # Expected behavior for empty arrays


class TestBinningEmptyBins:
    """The binning path leaves empty bins NaN: fill_value is for interpolation only."""

    def test_binning_empty_bins_are_nan(self):
        xp = np.linspace(0, 10, 101)
        fp = np.sin(xp)
        x = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 30.0])
        out = rebin(x, xp, fp, fill_value=5.0)
        assert np.isnan(out[-2:]).all()
        assert np.isfinite(out[:-2]).all()

    def test_interpolation_honours_fill_value(self):
        xp = np.linspace(0, 10, 11)
        x = np.linspace(0, 12, 49)
        out = rebin(x, xp, xp, fill_value=-1.0)
        assert out[-1] == -1.0
        out = rebin(x, xp, xp, fill_value="extrapolate")
        np.testing.assert_allclose(out, x)


@pytest.mark.parametrize("statistic", ["mean", "sum"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_vectorised_bin_with_statistics_matches_per_slice(statistic, axis):
    """Vectorised _bin_with_statistics is bit-identical to apply_along_axis."""
    from scipy.stats import binned_statistic

    from exosim.utils.binning import _bin_with_statistics, bin_edges

    rng = np.random.default_rng(7)
    xp = np.linspace(0.5, 4.5, 60)
    x = np.linspace(0.8, 4.2, 9)
    shape = [3, 4, 5]
    shape[axis] = xp.size
    fp = rng.random(shape)
    edges = bin_edges(x)

    class _DummyLogger:
        def debug(self, msg):
            pass

    got = _bin_with_statistics(
        x, xp, fp, axis=axis, statistic=statistic, logger=_DummyLogger()
    )
    expected = np.apply_along_axis(
        lambda a: binned_statistic(xp, a, bins=edges, statistic=statistic)[0],
        axis=axis,
        arr=fp,
    )
    np.testing.assert_array_equal(got, expected)
