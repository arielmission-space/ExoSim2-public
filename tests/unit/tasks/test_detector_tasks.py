"""
Unit tests for detector tasks in ExoSim2.

This module tests all detector-related tasks including dark current addition,
shot noise modeling, pixel non-linearity, saturation, readout noise,
cosmic ray simulation, and analog-to-digital conversion.
"""

import os
from copy import deepcopy

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.io import ascii
from astropy.table import Table

from exosim.models.signal import Counts
from exosim.output import SetOutput
from exosim.tasks.detector import (
    AccumulateSubExposures,
    AddConstantDarkCurrent,
    AddCosmicRays,
    AddDarkCurrentMapNumpy,
    AddGainDrift,
    AddKTC,
    AddNormalReadNoise,
    AddReadNoiseMapNumpy,
    AddShotNoise,
    AnalogToDigital,
    ApplyDeadPixelMapNumpy,
    ApplyDeadPixelsMap,
    ApplyPixelsNonLinearity,
    ApplySimpleSaturation,
    MergeGroups,
)
from exosim.utils import RunConfig


@pytest.fixture
def test_data_dir(tmp_path):
    """A folder of its own for each test: these tests only write there."""
    return tmp_path


class TestDarkCurrentOperations:
    """Test suite for dark current addition operations."""

    def test_constant_dark_current_values(self, test_data_dir):
        """
        Test constant dark current addition to sub-exposures.

        This test verifies that constant dark current is correctly added
        to detector sub-exposures with proper scaling by integration time.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = test_data_dir / "output_test.h5"
        output = SetOutput(str(fname))

        data = np.zeros((10, 10, 10))
        integration_times = np.ones(data.shape[0]) * u.s

        parameters = {"detector": {"dc_mean": 5 * u.ct / u.s}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addConstantDarkCurrent = AddConstantDarkCurrent()
            addConstantDarkCurrent(
                subexposures=input_signal,
                parameters=parameters,
                integration_times=integration_times,
            )

            np.testing.assert_array_equal(
                input_signal.dataset[0], np.ones((10, 10), dtype=np.float64) * 5
            )

        os.remove(fname)

    def test_dark_current_map_values(self, test_data_dir):
        """
        Test dark current map application to sub-exposures.

        This test verifies that spatially-varying dark current maps
        are correctly loaded and applied to detector data.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.zeros((10, 10, 10))
        integration_times = np.ones(data.shape[0]) * u.s

        dc = np.ones(data[0].shape) * 5
        dc_map_fname = os.path.join(test_data_dir, "dc_map.npy")
        np.save(dc_map_fname, dc)

        parameters = {"detector": {"dc_map_filename": dc_map_fname}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addDarkCurrentMapNumpy = AddDarkCurrentMapNumpy()
            addDarkCurrentMapNumpy(
                subexposures=input_signal,
                parameters=parameters,
                integration_times=integration_times,
            )

            np.testing.assert_array_equal(
                input_signal.dataset[0], np.ones((10, 10), dtype=np.float64) * 5
            )

        os.remove(fname)
        os.remove(dc_map_fname)

    def test_dark_current_map_error_handling(self, test_data_dir):
        """
        Test error handling for mismatched dark current map dimensions.

        This test verifies that appropriate errors are raised when
        dark current maps don't match detector dimensions.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((1000, 100, 100)) * 100
        integration_times = np.ones(data.shape[0]) * u.s

        # Create mismatched dimensions
        dc = np.ones((10, 20)) * 5
        dc_map_fname = os.path.join(test_data_dir, "dc_map.npy")
        np.save(dc_map_fname, dc)

        parameters = {"detector": {"dc_map_filename": dc_map_fname}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            addDarkCurrentMapNumpy = AddDarkCurrentMapNumpy()
            with pytest.raises(
                IOError, match="Map dimensions do not match signal shape"
            ):
                addDarkCurrentMapNumpy(
                    subexposures=input_signal,
                    parameters=parameters,
                    integration_times=integration_times,
                )

        os.remove(fname)
        os.remove(dc_map_fname)


class TestPixelNonLinearityOperations:
    """Test suite for pixel non-linearity operations."""

    def test_apply_nonlinearity_correction(self, test_data_dir):
        """
        Test application of pixel non-linearity correction.

        This test verifies that pixel non-linearity corrections are
        properly applied to detector counts, reducing signal at high levels.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        from exosim.tools import PixelsNonLinearity

        params = {
            "channel": {
                "value": "test",
                "detector": {
                    "spatial_pix": 10,
                    "spectral_pix": 10,
                    "well_depth": 10000 * u.ct,
                },
            }
        }

        pnl_dict = PixelsNonLinearity(params, show_results=False)

        data = np.ones((1, 10, 10)) * 10000

        fname = os.path.join(test_data_dir, "output_test_npl.h5")
        output = SetOutput(fname)
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                time=[0] * u.hr,
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            applyPixelsNonLinearity = ApplyPixelsNonLinearity()
            applyPixelsNonLinearity(
                subexposures=input_signal, parameters=pnl_dict.results["test"]
            )

            # Verify 5% reduction in signal due to non-linearity
            np.testing.assert_allclose(
                input_signal.dataset[0], np.ones((10, 10)) * 10000 * 0.95, rtol=1e-3
            )
            os.remove(fname)


class TestNoiseOperations:
    """Test suite for noise addition operations."""

    def test_shot_noise_statistics(self, test_data_dir):
        """
        Test shot noise addition with proper Poisson statistics.

        This test verifies that shot noise follows Poisson statistics
        with variance equal to the mean signal level.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((10, 10, 100)) * 10000

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addShotNoise = AddShotNoise()
            addShotNoise(subexposures=input_signal)

            # Test Poisson statistics: mean ≈ 10000, std ≈ sqrt(10000) = 100
            np.testing.assert_allclose(np.mean(input_signal.dataset), 10000, rtol=0.001)
            np.testing.assert_allclose(np.std(input_signal.dataset), 100, rtol=0.1)

        os.remove(fname)

    def test_shot_noise_rejects_nan(self, test_data_dir):
        """AddShotNoise raises a clear error on non-finite input."""
        import pytest

        fname = os.path.join(test_data_dir, "output_test_nan.h5")
        output = SetOutput(fname)
        data = np.ones((4, 4, 10)) * 100.0
        data[0, 0, :3] = np.nan
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            with pytest.raises(ValueError, match=r"3 non-finite values \(3 NaN\)"):
                AddShotNoise()(subexposures=input_signal)
        os.remove(fname)

    def test_read_noise_statistics(self, test_data_dir):
        """
        Test read noise addition with proper Gaussian statistics.

        This test verifies that read noise follows Gaussian distribution
        with specified standard deviation.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((1000, 100, 100)) * 100

        parameters = {"detector": {"read_noise_sigma": 1 * u.ct}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addNormalReadNoise = AddNormalReadNoise()
            addNormalReadNoise(subexposures=input_signal, parameters=parameters)

            # Test Gaussian statistics: mean ≈ 100, std ≈ 1
            np.testing.assert_allclose(np.median(input_signal.dataset), 100, atol=0.5)
            np.testing.assert_allclose(np.std(input_signal.dataset), 1, atol=0.1)

            # Test frame-by-frame statistics
            np.testing.assert_allclose(
                np.median(input_signal.dataset[0]), 100, atol=0.5
            )
            np.testing.assert_allclose(np.std(input_signal.dataset[0]), 1, atol=0.1)

            # Verify independence between frames
            with pytest.raises(AssertionError):
                np.testing.assert_array_equal(
                    input_signal.dataset[0],
                    input_signal.dataset[1],
                )

        os.remove(fname)

    def test_read_noise_map_application(self, test_data_dir):
        """
        Test read noise map application with spatial variations.

        This test verifies that spatially-varying read noise maps
        are correctly applied to detector data.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((1000, 64, 64)) * 100

        read_map_fname = os.path.join(test_data_dir, "read_map.npy")
        read = np.ones(data[0].shape)
        np.save(read_map_fname, read)

        parameters = {"detector": {"read_noise_filename": read_map_fname}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addReadNoiseMapNumpy = AddReadNoiseMapNumpy()
            addReadNoiseMapNumpy(subexposures=input_signal, parameters=parameters)

            # Test statistical properties
            np.testing.assert_allclose(np.median(input_signal.dataset), 100, atol=0.5)
            np.testing.assert_allclose(np.std(input_signal.dataset), 1, atol=0.1)

            # Test frame independence
            with pytest.raises(AssertionError):
                np.testing.assert_array_equal(
                    input_signal.dataset[0],
                    input_signal.dataset[1],
                )

        os.remove(fname)
        os.remove(read_map_fname)

    def test_read_noise_map_error_handling(self, test_data_dir):
        """
        Test error handling for mismatched read noise map dimensions.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((1000, 100, 100)) * 100

        read_map_fname = os.path.join(test_data_dir, "read_map.npy")
        read = np.ones((20, 10))  # Wrong dimensions
        np.save(read_map_fname, read)

        parameters = {"detector": {"read_noise_filename": read_map_fname}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            addReadNoiseMapNumpy = AddReadNoiseMapNumpy()
            with pytest.raises(
                IOError, match="Map dimensions do not match signal shape"
            ):
                addReadNoiseMapNumpy(subexposures=input_signal, parameters=parameters)

        os.remove(fname)
        os.remove(read_map_fname)

    def test_ktc_noise_behavior(self, test_data_dir):
        """
        Test kTC noise addition with proper correlation behavior.

        This test verifies that kTC noise is correctly added with
        proper correlation within ramps and independence between ramps.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.zeros((1000, 100, 100))
        state_machine = np.arange(0, 250).astype(int)
        state_machine = np.repeat(state_machine, 4)

        parameters = {"detector": {"ktc_sigma": 1 * u.ct}}
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addReadNoise = AddKTC()
            addReadNoise(
                subexposures=input_signal,
                state_machine=state_machine,
                parameters=parameters,
            )

            # Test overall statistics
            np.testing.assert_allclose(np.median(input_signal.dataset), 0, atol=0.5)
            np.testing.assert_allclose(np.std(input_signal.dataset), 1, atol=0.2)

            # Test frame statistics
            np.testing.assert_allclose(np.median(input_signal.dataset[0]), 0, atol=0.1)
            np.testing.assert_allclose(np.std(input_signal.dataset[0]), 1, atol=0.1)

            # Test correlation within same ramp
            np.testing.assert_equal(input_signal.dataset[0], input_signal.dataset[1])
            np.testing.assert_equal(input_signal.dataset[4], input_signal.dataset[5])

            # Test independence between different ramps
            with pytest.raises(AssertionError):
                np.testing.assert_array_equal(
                    input_signal.dataset[0],
                    input_signal.dataset[5],
                )

        os.remove(fname)

    @staticmethod
    def _ktc_run(fname, seed):
        """Add kTC noise to zeros with the given seed and return the result.

        Ramps are 4 sub-exposures long and the dataset is cut in chunks of
        ``RunConfig.chunk_size``, so new ramps start both inside a chunk and
        at the first sub-exposure of a chunk.
        """
        from exosim.utils import RunConfig

        data = np.zeros((200, 100, 100))
        state_machine = np.repeat(np.arange(50), 4)
        parameters = {"detector": {"ktc_sigma": 1 * u.ct}}
        RunConfig.random_seed = seed
        with SetOutput(fname).use(cache=True) as out:
            signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            AddKTC()(
                subexposures=signal,
                state_machine=state_machine,
                parameters=parameters,
            )
            chunk = signal.dataset.chunks[0]
            result = signal.dataset[()]
        os.remove(fname)
        return result, chunk

    def test_ktc_noise_follows_the_seed(self, test_data_dir):
        """
        The kTC offsets depend only on ``RunConfig.random_seed``.

        Two runs with the same seed give the same sub-exposures, a different
        seed gives different ones, and each ramp keeps one offset while the
        next ramp gets a new one, inside a chunk and across chunks.
        """
        from exosim.utils import RunConfig

        seed = RunConfig.random_seed
        fname = os.path.join(test_data_dir, "output_test_ktc_seed.h5")
        try:
            first, chunk = self._ktc_run(fname, 42)
            second, _ = self._ktc_run(fname, 42)
            other, _ = self._ktc_run(fname, 43)
        finally:
            RunConfig.random_seed = seed

        # ramps start inside chunks and at chunk starts
        assert chunk % 4 != 0
        assert chunk < first.shape[0]

        np.testing.assert_array_equal(first, second)
        assert not np.array_equal(first, other)
        for ramp in first.reshape(50, 4, 100, 100):
            assert np.all(ramp == ramp[0])
        offsets = first[::4]
        assert not np.any(np.all(offsets[1:] == offsets[:-1], axis=(1, 2)))


class TestDetectorEffectsOperations:
    """Test suite for detector effects and calibration operations."""

    def test_sub_exposure_accumulation(self, test_data_dir):
        """
        Test sub-exposure accumulation based on state machine.

        This test verifies that sub-exposures are correctly accumulated
        according to the detector state machine configuration.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((4, 10, 100)).astype(np.float64)
        state_machine = np.array([0, 0, 1, 1]).astype(int)

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            accumulateSubExposures = AccumulateSubExposures()
            accumulateSubExposures(
                subexposures=input_signal, state_machine=state_machine
            )

            # Verify accumulation: frames with same state are added together
            test_data = deepcopy(data)
            test_data[1] += test_data[0]
            test_data[3] += test_data[2]

            np.testing.assert_array_equal(input_signal.dataset[0:4], test_data)

        os.remove(fname)

    def test_single_ramp_accumulation_is_a_plain_cumsum(self, test_data_dir):
        # regression: a single-exposure state machine [0, 0, 0, 0] must give a
        # clean cumulative sum. The previous code read state_machine[-1] /
        # dataset[-1] for the first chunk and added the last frame as an offset.
        fname = os.path.join(test_data_dir, "output_test_single_ramp.h5")
        output = SetOutput(fname)
        data = np.ones((4, 6, 6)).astype(np.float64)
        with output.use(cache=True) as out:
            sig = Counts(
                spectral=np.arange(6),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            AccumulateSubExposures()(
                subexposures=sig, state_machine=np.zeros(4, dtype=int)
            )
            np.testing.assert_array_equal(
                np.asarray(sig.dataset)[:, 0, 0], [1.0, 2.0, 3.0, 4.0]
            )
        os.remove(fname)

    def test_simple_saturation(self, test_data_dir):
        """
        Test simple saturation clipping at well depth.

        This test verifies that pixel values exceeding the well depth
        are correctly clipped to the saturation level.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        parameters = {"detector": {"well_depth": 1000}}

        data = np.ones((10, 10, 10)) * 10
        data[0, 0, 0] = 1001  # Above well depth
        data[1, 1, 1] = 1100  # Well above well depth
        data[1, 1, 2] = 999  # Below well depth
        data[1, 1, 3] = 1000  # Exactly at well depth

        fname = os.path.join(test_data_dir, "output_test_sat.h5")
        output = SetOutput(fname)

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            applySimpleSaturation = ApplySimpleSaturation()
            applySimpleSaturation(subexposures=input_signal, parameters=parameters)

            # Verify saturation clipping
            assert input_signal.dataset[0, 0, 0] == 1000.0
            assert input_signal.dataset[1, 1, 1] == 1000.0
            assert input_signal.dataset[1, 1, 3] == 1000.0
            assert input_signal.dataset[1, 1, 2] == 999  # Below threshold unchanged

        os.remove(fname)

    def test_gain_drift_effects(self, test_data_dir):
        """
        Test gain drift modeling over time and wavelength.

        This test verifies that gain drift is correctly applied
        as a function of time and wavelength with proper amplitude.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        fname = os.path.join(test_data_dir, "output_test_gain.h5")
        output = SetOutput(fname)

        data = np.ones((100, 100, 100)) * 100
        time = np.arange(0, 100)

        parameters = {
            "detector": {
                "gain_drift": True,
                "gain_drift_task": AddGainDrift,
                "gain_drift_amplitude": 1e-2,
                "gain_coeff_order_t": 1,
                "gain_coeff_t_min": 1.0,
                "gain_coeff_t_max": 1.01,
                "gain_coeff_order_w": 1,
                "gain_coeff_w_min": 1.0,
                "gain_coeff_w_max": 1.01,
            }
        }
        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                time=time,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
                metadata={"integration_times": np.ones(100) * 1},
            )

            addGainDrift = AddGainDrift()
            addGainDrift(subexposures=input_signal, parameters=parameters)

            # Test gain drift amplitude
            signal_range = (
                np.max(input_signal.dataset) - np.min(input_signal.dataset)
            ) / np.min(input_signal.dataset)
            np.testing.assert_almost_equal(signal_range, 1e-2, decimal=4)

        os.remove(fname)


class TestDeadPixelOperations:
    """Test suite for dead pixel map operations."""

    def test_dead_pixel_table_map(self, test_data_dir):
        """
        Test dead pixel map application using coordinate tables.

        This test verifies that dead pixels specified in coordinate
        tables are correctly identified and set to zero.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        tab = Table()
        tab["spatial_coords"] = [0, 2, 4]
        tab["spectral_coords"] = [1, 3, 5]

        map_fname = os.path.join(test_data_dir, "dp_test.h5")

        ascii.write(tab, map_fname, format="ecsv", overwrite=True, delimiter=",")

        parameters = {"detector": {"dp_map": map_fname}}

        data = np.ones((10, 10, 10)) * 10

        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            applyDeadPixelsMap = ApplyDeadPixelsMap()
            applyDeadPixelsMap(subexposures=input_signal, parameters=parameters)

            # Verify dead pixels are set to zero
            assert input_signal.dataset[0, 0, 1] == 0.0
            assert input_signal.dataset[0, 2, 3] == 0.0
            assert input_signal.dataset[0, 4, 5] == 0.0
            # Verify live pixels are unchanged
            assert input_signal.dataset[0, 0, 3] == 10
            assert input_signal.dataset[0, 2, 1] == 10

        os.remove(fname)
        os.remove(map_fname)

    def test_dead_pixel_numpy_map(self, test_data_dir):
        """
        Test dead pixel map application using numpy arrays.

        This test verifies that dead pixels specified in numpy
        boolean maps are correctly applied to detector data.

        Parameters
        ----------
        test_data_dir : pathlib.Path
            Test data directory path
        """
        test_array = np.zeros((10, 10))
        test_array[0, 1] = 1
        test_array[2, 3] = 1
        test_array[4, 5] = 1

        map_fname = os.path.join(test_data_dir, "dp_test.npy")
        np.save(map_fname, test_array)

        parameters = {"detector": {"dp_map_filename": map_fname}}

        data = np.ones((10, 10, 10)) * 10

        fname = os.path.join(test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            applyDeadPixelMapNumpy = ApplyDeadPixelMapNumpy()
            applyDeadPixelMapNumpy(subexposures=input_signal, parameters=parameters)

            # Verify dead pixels are zeroed
            assert input_signal.dataset[0, 0, 1] == 0.0
            assert input_signal.dataset[0, 2, 3] == 0.0
            assert input_signal.dataset[0, 4, 5] == 0.0
            # Verify live pixels are preserved
            assert input_signal.dataset[0, 0, 3] == 10
            assert input_signal.dataset[0, 2, 1] == 10

        os.remove(fname)
        os.remove(map_fname)


class TestAnalogToDigitalConversion:
    """Test suite for analog-to-digital conversion operations."""

    @pytest.fixture(autouse=True)
    def _inject_test_data_dir(self, test_data_dir):
        """Inject test data directory for all test methods."""
        self.test_data_dir = test_data_dir

    def produce_ndrs(self, dtype, nbits):
        """
        Produce NDRs with specified data type and bit depth.

        Parameters
        ----------
        dtype : numpy.dtype
            Target data type for conversion
        nbits : int
            Number of bits for ADC conversion
        """
        fname = os.path.join(self.test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((1, 10, 10)).astype(np.float64)

        parameters = {"detector": {"ADC_num_bit": nbits, "ADC_gain": 0.5}}

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            analogToDigital = AnalogToDigital()
            ndrs = analogToDigital(
                subexposures=input_signal,
                output=input_signal.output,
                parameters=parameters,
            )

            test_data = (np.ones((10, 10)) * parameters["detector"]["ADC_gain"]).astype(
                dtype
            )

            np.testing.assert_array_equal(ndrs.dataset[0], test_data)

        os.remove(fname)

    def test_adc_32_bit_conversion(self):
        """Test 32-bit ADC conversion."""
        self.produce_ndrs(np.int32, 32)

    def test_adc_16_bit_conversion(self):
        """Test 16-bit ADC conversion."""
        self.produce_ndrs(np.int16, 16)

    def test_adc_8_bit_conversion(self):
        """Test 8-bit ADC conversion."""
        self.produce_ndrs(np.int8, 8)

    def test_adc_default_behavior(self):
        """Test ADC conversion with default bit depth."""
        fname = os.path.join(self.test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((1, 10, 10)).astype(np.float64)

        parameters = {"detector": {"ADC_gain": 0.5}}

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            analogToDigital = AnalogToDigital()
            ndrs = analogToDigital(
                subexposures=input_signal,
                output=input_signal.output,
                parameters=parameters,
            )

            test_data = (np.ones((10, 10)) * parameters["detector"]["ADC_gain"]).astype(
                "int32"
            )

            np.testing.assert_array_equal(ndrs.dataset[0], test_data)

        os.remove(fname)

    def test_adc_float_bit_depth(self):
        """Test ADC conversion with float bit depth."""
        self.produce_ndrs(np.int8, 16.0)

    def test_adc_non_standard_bits(self):
        """Test ADC conversion with non-standard bit depth."""
        self.produce_ndrs(np.int16, 12)

    def test_adc_invalid_float_bits(self):
        """Test error handling for invalid float bit depth."""
        with pytest.raises(TypeError):
            self.produce_ndrs(np.int16, 12.5)

    def test_adc_excessive_bits(self):
        """Test error handling for excessive bit depth."""
        with pytest.raises(
            ValueError, match=r"ADC bit depth .* exceeds maximum allowed"
        ):
            self.produce_ndrs(np.int32, 34)


class TestGroupOperations:
    """Test suite for group merging operations."""

    @pytest.fixture(autouse=True)
    def _inject_test_data_dir(self, test_data_dir):
        """Inject test data directory for all test methods."""
        self.test_data_dir = test_data_dir

    def test_group_merging(self):
        """
        Test merging of detector groups.

        This test verifies that detector groups are correctly merged
        according to the specified number of groups and NDRs.
        """
        fname = os.path.join(self.test_data_dir, "output_test.h5")
        output = SetOutput(fname)

        data = np.ones((6, 10, 100)).astype(np.float64)
        data[1] += 1
        data[2] += 2
        data[4] += 1
        data[5] += 2

        n_groups = 2
        n_ndrs = 3

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 100),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            mergeGroups = MergeGroups()
            output_signal = mergeGroups(
                subexposures=input_signal,
                n_groups=n_groups,
                n_ndrs=n_ndrs,
                output=out,
            )

            # Verify merged group structure
            test_data = np.ones((2, 10, 100)).astype(np.float64) * 2

            np.testing.assert_array_equal(output_signal.dataset[0:2], test_data)

        os.remove(fname)


class TestCosmicRayOperations:
    """Test suite for cosmic ray simulation operations."""

    @pytest.fixture(autouse=True)
    def _inject_test_data_dir(self, test_data_dir):
        """Inject test data directory for all test methods."""
        self.test_data_dir = test_data_dir

    def test_cosmic_ray_interaction_counts(self):
        """
        Test cosmic ray interaction rate and detection.

        With ``cosmic_rays_rate`` set so that the scaled rate is 1 ct/s over a
        total integration time of 11 s (10 frames, one of them doubled), the
        model must generate exactly 11 single-pixel events. The event count is
        read from the cosmic-ray table so that two events landing on the same
        pixel do not undercount it.
        """
        fname = os.path.join(self.test_data_dir, "output_test_cr.h5")
        output = SetOutput(fname)

        data = np.zeros((10, 100, 100))
        parameters = {
            "detector": {
                "spatial_pix": 100,
                "spectral_pix": 100,
                "well_depth": 10000,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 1 / 100 / 100 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1,
            },
        }
        integration_times = np.ones(10)
        integration_times[1] *= 2  # Double integration time for one frame
        expected_total_events = 11  # 10 frames + 1 extra for the doubled frame

        original_seed = RunConfig.random_seed
        RunConfig.random_seed = 42
        try:
            with output.use(cache=True) as out:
                input_signal = Counts(
                    spectral=np.arange(0, 10),
                    data=data,
                    shape=data.shape,
                    cached=True,
                    output=out,
                    dataset_name="SubExposures",
                    output_path=None,
                    dtype=np.float64,
                )

                addCosmicRays = AddCosmicRays()
                addCosmicRays(
                    subexposures=input_signal,
                    parameters=parameters,
                    integration_times=integration_times,
                    output=out,
                )

                saturated_per_frame = [
                    np.count_nonzero(input_signal.dataset[t] == 10000)
                    for t in range(input_signal.dataset.shape[0])
                ]

            with h5py.File(fname, "r") as stored:
                group = stored["cosmic rays"]
                events_counter = group["cosmic events counter"][...]
                n_event_rows = group["cosmic rays events"].shape[0]

            # One table row per generated event, and the per-frame counter sums
            # to the same total, independent of where the pixels land.
            assert n_event_rows == expected_total_events
            assert int(np.sum(events_counter)) == expected_total_events

            # Every event is a single-pixel saturation, so a frame can never show
            # more saturated pixels than events assigned to it (two events on the
            # same pixel would show fewer).
            for saturated, assigned in zip(
                saturated_per_frame, events_counter, strict=True
            ):
                assert saturated <= assigned
        finally:
            RunConfig.random_seed = original_seed

        os.remove(fname)

    def test_randomised_events_and_output_group(self):
        fname = os.path.join(self.test_data_dir, "output_test_cr_rand.h5")
        output = SetOutput(fname)
        data = np.zeros((4, 40, 40))
        parameters = {
            "detector": {
                "spatial_pix": 40,
                "spectral_pix": 40,
                "well_depth": 10000,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 1 / 40 / 40 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1,
                "cosmic_rays_randomise": True,
            },
        }
        from exosim.utils import RunConfig

        RunConfig.random_seed = 7
        with output.use(cache=True) as out:
            se = Counts(
                spectral=np.arange(4),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            AddCosmicRays()(
                subexposures=se,
                parameters=parameters,
                integration_times=np.ones(4),
                output=out.create_group("run"),
            )
        import h5py

        with h5py.File(fname, "r") as f:
            assert "run/cosmic rays" in f
            assert "run/cosmic rays/random seed" in f
        os.remove(fname)

    def test_interaction_shape_probabilities_over_one_raise(self):
        fname = os.path.join(self.test_data_dir, "output_test_cr_bad.h5")
        output = SetOutput(fname)
        data = np.zeros((2, 20, 20))
        parameters = {
            "detector": {
                "spatial_pix": 20,
                "spectral_pix": 20,
                "well_depth": 10000,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 1 / 20 / 20 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1,
                "interaction_shapes": {"line_v": 0.7, "line_h": 0.7},
            },
        }
        with output.use(cache=True) as out:
            se = Counts(
                spectral=np.arange(2),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            with pytest.raises(ValueError, match="probability greater than 1"):
                AddCosmicRays()(
                    subexposures=se,
                    parameters=parameters,
                    integration_times=np.ones(2),
                )
        if os.path.exists(fname):
            os.remove(fname)

    def test_interaction_shape_probabilities_under_one_do_not_crash(self):
        # regression: {'single': 0.5} sums to 0.5 and the code did not top it
        # up, so a cosmic ray with rand > 0.5 hit an unbound 'shape' variable
        from exosim.utils import RunConfig

        fname = os.path.join(self.test_data_dir, "output_test_cr_under.h5")
        output = SetOutput(fname)
        data = np.zeros((3, 40, 40))
        parameters = {
            "detector": {
                "spatial_pix": 40,
                "spectral_pix": 40,
                "well_depth": 1000,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 20 / 40 / 40 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1,
                "interaction_shapes": {"single": 0.5},
            },
        }
        RunConfig.random_seed = 3
        with output.use(cache=True) as out:
            se = Counts(
                spectral=np.arange(40),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            AddCosmicRays()(
                subexposures=se, parameters=parameters, integration_times=np.ones(3)
            )
            assert np.any(np.asarray(se.dataset) == 1000)
        if os.path.exists(fname):
            os.remove(fname)

    def shape_test(self, shape, n_pix):
        """
        Test cosmic ray interaction shapes.

        Parameters
        ----------
        shape : str
            Cosmic ray interaction shape
        n_pix : int
            Expected number of affected pixels
        """
        fname = self.test_data_dir / "output_test_cr.h5"
        output = SetOutput(str(fname))

        data = np.zeros((1, 100, 100))
        parameters = {
            "detector": {
                "spatial_pix": 100,
                "spectral_pix": 100,
                "well_depth": 10000,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 1 / 100 / 100 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1,
                "interaction_shapes": {shape: 1},
            },
        }
        integration_times = [1]

        with output.use(cache=True) as out:
            input_signal = Counts(
                spectral=np.arange(0, 10),
                data=data,
                shape=data.shape,
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )

            addCosmicRays = AddCosmicRays()
            addCosmicRays(
                subexposures=input_signal,
                parameters=parameters,
                integration_times=integration_times,
            )

            n_sat = np.where(input_signal.dataset[0] == 10000)[0]
            assert len(n_sat) <= n_pix
        os.remove(fname)

    def test_cosmic_ray_shapes_single(self):
        """Test single pixel cosmic ray interactions."""
        self.shape_test("single", 1)

    def test_cosmic_ray_shapes_line_horizontal(self):
        """Test horizontal line cosmic ray interactions."""
        self.shape_test("line_h", 2)

    def test_cosmic_ray_shapes_line_vertical(self):
        """Test vertical line cosmic ray interactions."""
        self.shape_test("line_v", 2)

    def test_cosmic_ray_shapes_quad(self):
        """Test quad pixel cosmic ray interactions."""
        self.shape_test("quad", 4)

    def test_cosmic_ray_shapes_cross(self):
        """Test cross-shaped cosmic ray interactions."""
        self.shape_test("cross", 5)

    def test_cosmic_ray_shapes_rect_horizontal(self):
        """Test horizontal rectangle cosmic ray interactions."""
        self.shape_test("rect_h", 6)

    def test_cosmic_ray_shapes_rect_vertical(self):
        """Test vertical rectangle cosmic ray interactions."""
        self.shape_test("rect_v", 6)


class TestMapHooks:
    """The map variants only load their map: the base class adds it, chunk by
    chunk, with one random draw per chunk for the noise."""

    @staticmethod
    def _signal(out, data):
        return Counts(
            spectral=np.arange(data.shape[2]),
            data=data,
            shape=data.shape,
            cached=True,
            output=out,
            dataset_name="SubExposures",
            output_path=None,
            dtype=np.float64,
        )

    def test_read_noise_sigma_from_the_configuration(self):
        sigma = AddNormalReadNoise().read_noise_sigma(
            {"detector": {"read_noise_sigma": 3 * u.ct}}, None
        )
        assert sigma == 3.0

    def test_read_noise_one_draw_per_chunk(self, test_data_dir, monkeypatch):
        class ZeroNoise(AddNormalReadNoise):
            def read_noise_sigma(self, parameters, subexposures):
                return 0.0

        monkeypatch.setattr(RunConfig, "chunk_size", 0.01)
        data = np.ones((40, 8, 8))
        with SetOutput(str(test_data_dir / "rn.h5")).use(cache=True) as out:
            sig = self._signal(out, data.copy())
            n_chunks = int(np.ceil(data.shape[0] / sig.dataset.chunks[0]))
            grp = out.create_group("record")
            ZeroNoise()(subexposures=sig, parameters={}, output=grp)
            np.testing.assert_array_equal(sig.dataset[()], data)
        import h5py

        with h5py.File(test_data_dir / "rn.h5") as f:
            assert len(f["record/read noise/random_seed"]) == n_chunks > 1

    def test_read_noise_map_shape_is_checked(self, test_data_dir):
        np.save(test_data_dir / "rn.npy", np.ones((3, 3)))
        with SetOutput(str(test_data_dir / "rn.h5")).use(cache=True) as out:
            sig = self._signal(out, np.ones((4, 8, 8)))
            task = AddReadNoiseMapNumpy()
            task.set_log_name()
            with pytest.raises(OSError, match="Map dimensions"):
                task.read_noise_sigma(
                    {"detector": {"read_noise_filename": test_data_dir / "rn.npy"}},
                    sig,
                )

    def test_dark_current_from_a_subclass_map(self, test_data_dir):
        rate = np.arange(64.0).reshape(8, 8) * u.ct / u.s

        class MapDarkCurrent(AddConstantDarkCurrent):
            def dark_current(self, parameters, subexposures):
                return rate

        times = np.array([1.0, 2.0, 0.5]) * u.s
        with SetOutput(str(test_data_dir / "dc.h5")).use(cache=True) as out:
            sig = self._signal(out, np.zeros((3, 8, 8)))
            MapDarkCurrent()(subexposures=sig, parameters={}, integration_times=times)
            expected = rate.value[np.newaxis] * times.value[:, np.newaxis, np.newaxis]
            np.testing.assert_array_equal(sig.dataset[()], expected)

    def test_alive_pixels_from_a_numpy_map(self, test_data_dir):
        dead = np.zeros((4, 5), dtype=bool)
        dead[1, 2] = dead[3, 0] = True
        np.save(test_data_dir / "dp.npy", dead)
        alive = ApplyDeadPixelMapNumpy().alive_pixels_map(
            None, {"detector": {"dp_map_filename": test_data_dir / "dp.npy"}}, None
        )
        np.testing.assert_array_equal(alive, (~dead).astype(int))


class TestOptimisedDetectorKernels:
    def test_cosmic_rays_zero_event_chunks_preserve_seed_stream(self, test_data_dir):
        """Skipping zero-event chunks/frames leaves RunConfig.random_seed and subsequent draws bit-identical."""
        from exosim.utils import RunConfig

        parameters = {
            "detector": {
                "spatial_pix": 8,
                "spectral_pix": 8,
                "well_depth": 5000.0,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 0.0 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1.0,
                "cosmic_rays_randomise": False,
            }
        }
        n_frames = 10
        RunConfig.random_seed = 123
        with SetOutput(str(test_data_dir / "cr_zero.h5")).use(cache=True) as out:
            se = Counts(
                spectral=np.arange(8),
                data=np.zeros((n_frames, 8, 8)),
                shape=(n_frames, 8, 8),
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            AddCosmicRays()(
                subexposures=se,
                parameters=parameters,
                integration_times=np.ones(n_frames),
                output=out.create_group("run"),
            )
            seed_after = RunConfig.random_seed
            draw_after = RunConfig.random_generator.normal(0, 1, 5)

        # Reference: count_events consumes 1 RNG call (multinomial), then 2 empty choice() calls per frame.
        RunConfig.random_seed = 123
        _ = RunConfig.random_generator.multinomial(0, np.full(n_frames, 1.0 / n_frames))
        for _ in range(n_frames):
            _ = RunConfig.random_generator.choice(8, 0)
            _ = RunConfig.random_generator.choice(8, 0)
        assert seed_after == RunConfig.random_seed
        np.testing.assert_array_equal(
            draw_after, RunConfig.random_generator.normal(0, 1, 5)
        )

    def test_cosmic_ray_table_lists_every_saturated_pixel(self, tmp_path):
        """The list of pixels of a large event is stored whole."""
        n_pix, well_depth = 40, 5000.0
        parameters = {
            "detector": {
                "spatial_pix": n_pix,
                "spectral_pix": n_pix,
                "well_depth": well_depth,
                "delta_pix": 1 * u.cm,
                "cosmic_rays_rate": 20 / n_pix**2 * u.ct / u.cm**2 / u.s,
                "saturation_rate": 1,
                "interaction_shapes": {"rect_h": 1},
            }
        }
        RunConfig.random_seed = 3
        path = tmp_path / "cosmic_rays.h5"
        with SetOutput(str(path)).use(cache=True) as out:
            se = Counts(
                spectral=np.arange(n_pix),
                data=np.zeros((1, n_pix, n_pix)),
                shape=(1, n_pix, n_pix),
                cached=True,
                output=out,
                dataset_name="SubExposures",
                output_path=None,
                dtype=np.float64,
            )
            AddCosmicRays()(
                subexposures=se,
                parameters=parameters,
                integration_times=np.ones(1),
                output=out,
            )
            hit = np.argwhere(np.asarray(se.dataset)[0] == well_depth)
        with h5py.File(path) as f:
            events = f["cosmic rays/cosmic rays events"][()]
        # the text of an event used to be cut at 16 characters
        assert max(len(text) for text in events["saturated_pix"]) > 16
        listed = set()
        n_whole = 0
        for event in events:
            pixels = event["saturated_pix"].decode().strip("()").split(")(")
            # 3 x 2 pixels, unless the event goes over the edge of the detector
            if event["spectral_pix"] + 2 < n_pix and event["spatial_pix"] + 1 < n_pix:
                assert len(pixels) == 6
                n_whole += 1
            listed.update(tuple(int(v) for v in p.split(",")) for p in pixels)
        assert n_whole > 0
        assert listed == {(x, y) for y, x in hit.tolist()}

    def test_pnl_horner_matches_direct_polynomial(self, test_data_dir):
        """Horner evaluation matches direct power sum for order 1, order 5 and empty map."""
        rng = np.random.default_rng(17)
        data = rng.uniform(0.0, 1e4, size=(6, 4, 5))
        for order in (0, 1, 5):
            pnl_map = rng.uniform(0.0, 1e-6, size=(order, 4, 5))
            if order > 0:
                pnl_map[0] = 1.0
            with SetOutput(str(test_data_dir / f"pnl_o{order}.h5")).use(
                cache=True
            ) as out:
                se = Counts(
                    spectral=np.arange(5),
                    data=data.copy(),
                    shape=data.shape,
                    cached=True,
                    output=out,
                    dataset_name="SubExposures",
                    output_path=None,
                    dtype=np.float64,
                )
                ApplyPixelsNonLinearity()(subexposures=se, parameters={"map": pnl_map})
                got = np.asarray(se.dataset)
            expected = np.zeros_like(data)
            for i in range(order):
                expected += data ** (i + 1) * pnl_map[i]
            np.testing.assert_allclose(got, expected, rtol=1e-14, atol=0.0)
