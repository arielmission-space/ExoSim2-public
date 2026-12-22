import numpy as np
from joblib import Parallel, delayed
from tqdm.auto import tqdm

import exosim.output as output
from exosim.tasks.task import Task
from exosim.utils import RunConfig


class ApplyIntraPixelResponseFunction(Task):
    """
    It applies the intra pixel response function to the plane

    Returns
    -------
    :class:`~exosim.models.signal.Signal`
        focal plane array (irf applied)
    """

    def __init__(self):
        """
        Parameters
        __________
        focal_plane: :class:`~exosim.models.signal.Signal`
            focal plane array
        irf_kernel	: 2D array
            the irf kernel image
        irf_kernel_delta  : scalar
            the irf kernel sampling interval in microns
        output: :class:`~exosim.output.output.Output` (optional)
            output file
        convolution_method: str (optional)
            convolution method to use. Supported methods are:
            `fftconvolve` (:func:`scipy.signal.fftconvolve`),
            `convolve` (:func:`scipy.signal.convolve`),
            `ndimage.convolve` (:func:`scipy.ndimage.convolve`),
            `fast_convolution` (:func:`exosim.utils.convolution.fast_convolution`)
        """

        self.add_task_param("focal_plane", "focal plane")
        self.add_task_param("irf_kernel", " the irf kernel image")
        self.add_task_param(
            "irf_kernel_delta", "the irf kernel sampling interval in microns"
        )
        self.add_task_param("output", "output file", None)
        self.add_task_param("convolution_method", "convolution method", "fftconvolve")

    def execute(self):
        focal_plane = self.get_task_param("focal_plane")
        irf_kernel = self.get_task_param("irf_kernel")
        irf_kernel_delta = self.get_task_param("irf_kernel_delta")
        convolution_method = self.get_task_param("convolution_method")

        if focal_plane.metadata.get("pixel_response_applied"):
            self.info(
                f"{focal_plane.dataset_name}: the pixel response is already applied "
                "(PRF population), the IRF is not applied again"
            )
            self.set_output(focal_plane)
            return

        self.info(f"applying pixel response function to {focal_plane.dataset_name}")

        output_file = self.get_task_param("output")
        if output_file and issubclass(output_file.__class__, output.Output):
            output_group = output_file.create_group("irf")

            # Write irf_kernel if it doesn't exist
            try:
                output_group.write_array("irf_kernel", irf_kernel)
            except ValueError as e:
                if "name already exists" in str(e):
                    pass  # Skip if dataset already exists
                else:
                    raise e

            # Write irf_kernel_delta if it doesn't exist
            try:
                output_group.write_array("irf_kernel_delta", irf_kernel_delta)
            except ValueError as e:
                if "name already exists" in str(e):
                    pass  # Skip if dataset already exists
                else:
                    raise e

        img_delta = focal_plane.metadata["focal_plane_delta"]
        convolution_func, kwargs = self.select_convoltion_func(
            convolution_method, irf_kernel, irf_kernel_delta, img_delta
        )

        Parallel(n_jobs=RunConfig.n_job, require="sharedmem")(
            delayed(self._apply_to_time_slice)(focal_plane, t, convolution_func, kwargs)
            for t in tqdm(
                range(focal_plane.time.size),
                total=focal_plane.time.size,
                desc=f"applying {convolution_method}",
            )
        )

        # the FFT methods leave tiny negative values (rounding, about 1e-17 of
        # the peak) where there is no light: they are set to a negligible
        # positive value
        negative = focal_plane.data < 0.0
        if negative.any():
            self.debug(
                f"{negative.sum()} negative values set to 1e-30 "
                f"(most negative: {focal_plane.data.min():.3g})"
            )
            focal_plane.data = np.where(negative, 1e-30, focal_plane.data)

        self.set_output(focal_plane)

    def select_convoltion_func(self, method, irf, irf_delta, img_delta):
        func, kwargs = None, None

        if method == "fftconvolve":
            from scipy.signal import fftconvolve

            kwargs = {"in2": irf, "mode": "same"}
            func = fftconvolve
        elif method == "convolve":
            from scipy.signal import convolve

            kwargs = {"in2": irf, "mode": "same"}
            func = convolve
        elif method == "ndimage.convolve":
            from scipy.ndimage import convolve

            # zeros beyond the edges, as the other methods: light near one
            # edge must not reappear on the opposite one
            kwargs = {"weights": irf, "mode": "constant", "cval": 0.0}
            func = convolve
        elif method == "fast_convolution":
            from exosim.utils.convolution import fast_convolution

            kwargs = {
                "delta_im": img_delta,
                "ker": irf,
                "delta_ker": irf_delta,
            }
            func = fast_convolution
        else:
            raise ValueError(f"{method} convolution method not supported")
        self.debug(f"convolution method: {method}. Selected function is {func}")
        self.debug(f"keywords: {kwargs}")
        return func, kwargs

    def _apply_to_time_slice(self, focal_plane, t, convolution_func, kwargs):
        """
        Applies convolution to a single time slice using padding to reduce border effects.
        """
        focal_plane.data[t] = convolution_func(focal_plane.data[t], **kwargs)
