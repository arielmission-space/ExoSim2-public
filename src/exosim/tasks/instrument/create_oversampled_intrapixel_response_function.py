import astropy.units as u
import numpy as np

from exosim.tasks.instrument.create_intrapixel_response_function import (
    CreateIntrapixelResponseFunction,
    irf_axis_response,
    irf_extent_pixels,
)


class CreateOversampledIntrapixelResponseFunction(CreateIntrapixelResponseFunction):
    def model(self, parameters):
        """
        This class produces an oversampled version of the intrapixel response function.
        This kernel is zero-padded to the size of the PSF.
        This version is compatible with :func:`exosim.utils.convolution.fast_convolution` convolution function.


        Estimate the detector pixel response function with the prescription of
        Barron et al., PASP, 119, 466-475 (2007).
        As in :class:`~exosim.tasks.instrument.create_intrapixel_response_function.CreateIntrapixelResponseFunction` the response is sampled
        over the pixel and its neighbours (diffusion tails) and normalised to
        sum ``osf**2``.

        Parameters
        ----------
        oversampling: int
                number of samples in each resolving element. The
                final shape of the response function would be shape*osf
        delta_pix: :class:`astropy.units.Quantity`
                Physical size of the detector pixel in microns
        diffusion_length: :class:`astropy.units.Quantity`
                diffusion length in microns
        intra_pix_distance: :class:`astropy.units.Quantity`
                distance between two adjacent detector pixels
                in microns

        Returns
        -------
        kernel	: 2D array
                the kernel image
        kernel_delta  : :class:`astropy.units.Quantity`
                        the kernel sampling interval in microns
        """
        if "oversampling" in parameters["detector"]:
            osf = (
                8 * parameters["detector"]["oversampling"]
            )  # activate for old convolution
        else:
            osf = 7  # activate for old convolution

        # TODO find a better zeroing method. It should be enough if the zeros are twice the size of the kernel.
        psf_shape = parameters["psf_shape"]

        delta = parameters["detector"]["delta_pix"]
        if "diffusion_length" in parameters["detector"]:
            lx = parameters["detector"]["diffusion_length"]
        else:
            lx = 0.0 * u.um
        if "intra_pix_distance" in parameters["detector"]:
            ipd = parameters["detector"]["intra_pix_distance"]
        else:
            ipd = 0 * u.um

        if not isinstance(osf, int):
            osf = int(osf)

        lx += 1e-20 * u.um  # to avoid problems if user pass lx=0
        lx = lx.to(delta.unit)

        kernel = np.zeros((psf_shape[0] * osf, psf_shape[1] * osf))
        self.debug(f"kernel size: {kernel.shape}")

        # prepare the kernel stamp grid: the pixel and K neighbouring pixels on
        # each side (the diffusion tails fall outside the pixel footprint)
        kernel_delta = delta / osf
        yc, xc = np.array(kernel.shape) // 2
        n_ext = irf_extent_pixels(delta, lx)
        half = osf * (n_ext + 1)
        half_y = min(half, kernel.shape[0] // 2)
        half_x = min(half, kernel.shape[1] // 2)
        yy = np.arange(-half_y, half_y) * kernel_delta
        xx = np.arange(-half_x, half_x) * kernel_delta

        resp_y = irf_axis_response(yy, delta, lx, ipd)
        resp_x = irf_axis_response(xx, delta, lx, ipd)
        kernel_stamp = np.outer(resp_y, resp_x)

        # Normalise the kernel such that a flat field is conserved
        kernel_stamp *= osf * osf / kernel_stamp.sum()
        # put back the kernel stamp
        x_off = kernel.shape[1] // 2 - kernel_stamp.shape[1] // 2
        y_off = kernel.shape[0] // 2 - kernel_stamp.shape[0] // 2

        kernel[
            y_off : y_off + kernel_stamp.shape[0],
            x_off : x_off + kernel_stamp.shape[1],
        ] = kernel_stamp

        # roll to use for the fast fft convolve
        kernel = np.roll(kernel, -xc, axis=1)
        kernel = np.roll(kernel, -yc, axis=0)

        return kernel, kernel_delta

        # Author note: previous version was computing the pixel irf shape on the full kernel and then setting to 0 all other pixels.
        # That method resulted in a very slow computation of arctan and huge memory requiring for high osf.
        # This "kernel stamp" solution return the same kernel (with relative differences under 1e-8 - tested on 2022/05/19)
        # but very lower computing time.
        # TEST: using osf 12 psf =(64,64): previous method took 4.2s, new method takes 6ms with)
        # This method removes the memory problem: not much of RAM used for this computation
        # tested on jupyter notebook on 2022/05/19. L.V.M.
