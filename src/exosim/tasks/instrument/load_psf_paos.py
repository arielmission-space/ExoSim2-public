import os
import re

import astropy.units as u
import h5py
import numpy as np
from scipy.interpolate import RectBivariateSpline, interp1d

import exosim.tasks.instrument.load_psf as load_psf
from exosim.log.structlog_config import ExoSimLogger
from exosim.utils.aperture import find_rectangular_aperture
from exosim.utils.psf import scale_psf_image

# the ExoSim logger: the standard one reaches neither the log file nor, below
# WARNING, the terminal
logger = ExoSimLogger(__name__)


class LoadPsfPaos(load_psf.LoadPsf):
    """
    It loads the PSFs from a PAOS file.
    Each PAOS file contains a PSF vs wavelength.
    The task loads the PSF cube provided by the `filename` parameter.
    The PSF are then interpolated over a grid matching the one used to produce the focal planes,
    to convert them into the physical units.
    The resampling conserves the flux exactly: each PAOS sample is the integral over its own cell and each sub-pixel
    holds the sum of the overlaps of the PAOS cells with it, so that the window contains its true share of the PAOS volume
    (the sum of the squared PAOS amplitude, which already accounts for the transmission loss of the optical path).
    The energy of the PAOS PSF that falls outside the window is therefore *not* put back into the core.
    The PSF are then interpolated over a wavelength grid matching the one used to for the focal plane, producing the cube.
    Between the PAOS wavelengths the images are linearly interpolated. Outside them the image of the nearest PAOS
    wavelength is scaled in size proportionally to the wavelength, conserving its energy
    (:func:`~exosim.utils.psf.scale_psf_image`), because a linear extrapolation of the images gives negative,
    unphysical PSFs. This is exact for the diffraction pattern and keeps the aberrations of the edge wavelength.
    Then, the PSF cube is repeated on the temporal axis, because no temporal variation is considered in this Task.

    The reading of the file is kept apart from the resampling, in three methods: :meth:`_psf_keys` lists the
    wavelength entries of the file, :meth:`load_wl_sampled` gives the wavelength of one entry and
    :meth:`_read_image` its intensity image with the sample pitch of each array axis. A loader for another file
    layout (for example an ensemble of PSFs of which one is chosen) subclasses this task and replaces only these
    three, keeping the flux-conserving resampling, the wavelength interpolation and the PRF tabulation.

    Examples
    --------
    A loader for a layout with one group per wavelength in nm::

        class MyLayout(LoadPsfPaos):
            def _psf_keys(self, data):
                return [k for k in data if k.isdigit()]

            @staticmethod
            def load_wl_sampled(wl, data):
                return float(wl) * 1e-9  # m

            def _read_image(self, wl, data, parameters):
                d = data[wl]["image"]
                return (
                    d[()],
                    d.attrs["pitch0"] * u.um,
                    d.attrs["pitch1"] * u.um,
                )

    Returns
    -------
    :class:`~numpy.ndarray`
        cube of psfs.  axis=0 is time, axis=1 is wavelength, axis=2 is spatial direction, axis=3 is spectral direction.
    """

    def model(self, filename, parameters, wavelength, time):
        self.debug("loading PAOS psf")

        if "psf" in parameters and "time_dependence" in parameters["psf"]:
            timeDependence = parameters["psf"]["time_dependence"]
        else:
            timeDependence = True
        oversampling = parameters["detector"].get("oversampling", 1)
        delta_pix = parameters["detector"].get("delta_pix", 1) / oversampling
        with h5py.File(os.path.expanduser(filename), "r") as data:
            # find the sampled wl
            wl_sampled_h5 = self._psf_keys(data)

            # load psf interpolated into the window
            psf_cube = [
                self.load_imac(
                    wl,
                    data,
                    parameters,
                    oversampling,
                    delta_pix,
                )
                for wl in wl_sampled_h5
            ]
            wl_sampled = [self.load_wl_sampled(wl, data) for wl in wl_sampled_h5]

        wl_sampled = np.array(wl_sampled) * u.m
        psf_cube = np.array(psf_cube)

        # wl_interpolate to the output wl grid
        psf_out = self.wl_interpolate(psf_cube, wavelength, wl_sampled.to(u.um))

        del psf_cube

        # repeat over time
        psf_cube_out = psf_out[np.newaxis, ...]
        del psf_out

        if timeDependence:
            psf_cube_out = np.repeat(psf_cube_out, time.size, axis=0)
        return psf_cube_out

    def _psf_keys(self, data):
        """
        Names of the wavelength entries of an opened PSF file.

        In a PAOS file they are the groups named after the wavelength in micron
        (``"0.7"``, ``"1.95"``); other entries, such as ``info``, are skipped.
        Replace this method to read another layout.

        Parameters
        ----------
        data: :class:`h5py.File`
            opened PSF file

        Returns
        -------
        list of str
            the keys, in the order of the file
        """
        temp = re.compile(r"\d+(?:\.\d*)")
        return [ele for ele in data if temp.match(ele)]

    def _read_image(self, wl, data, parameters):
        """
        Intensity image of one wavelength entry and the pitch of its array axes.

        In a PAOS file the image is the squared amplitude of the last surface of
        the group (sorted by name). Its volume is the fraction of the energy
        reaching the focal plane, so the transmission loss of the optical path is
        included. Axis 0 of the array is sampled with the file ``dy`` and axis 1
        with ``dx``. Replace this method to read another layout: the resampling
        expects an image whose samples are the energy in their cell.

        Parameters
        ----------
        wl: str
            wavelength entry, one of :meth:`_psf_keys`
        data: :class:`h5py.File`
            opened PSF file
        parameters: dict
            channel parameters (the PAOS layout does not use them; another layout
            may read its options from ``parameters["psf"]``)

        Returns
        -------
        :class:`numpy.ndarray`
            intensity image
        :class:`~astropy.units.Quantity`
            pitch of array axis 0 (the spatial direction of the channel)
        :class:`~astropy.units.Quantity`
            pitch of array axis 1 (the spectral direction of the channel)
        """
        data_wl_surfaces = sorted(data[wl].keys())
        data_cube = data[wl][data_wl_surfaces[-1]]
        ima = data_cube["amplitude"][()] * data_cube["amplitude"][()]
        return ima, data_cube["dy"][()] * u.m, data_cube["dx"][()] * u.m

    @staticmethod
    def load_wl_sampled(wl, data):
        """
        extract the wavelength from the data stored in the surfaces

        Parameters
        ----------
        wl: str
            wavelength
        data: :class:`h5py.File`
            opened HDF5 file

        Returns
        -------
        float:
            wavelength

        """
        data_wl_surfaces = list(data[wl].keys())
        data_wl_surfaces.sort()
        data_cube = data[wl][data_wl_surfaces[-1]]
        return float(data_cube["wl"][()])

    def load_imac(self, wl, data, parameters, oversampling, delta_pix):
        """
        Returns the PSF resampled to the detector sub-pixel size.
        The resampling is exact and flux conserving: each PAOS sample (squared amplitude) is treated as the
        integral of the intensity over its own rectangular cell
        (``dx * dy``, centred on the sample) and each sub-pixel holds the sum
        of the overlaps of the PAOS cells with it (separable overlap
        matrices). Each sub-pixel therefore holds the *flux in its cell*
        (integrated), not a point value; the IRF box sum in the focal-plane
        population then turns it into the exact pixel integral. The PAOS
        energy inside the window is conserved exactly at any oversampling,
        and the PSF is zero outside the PAOS array.

        Parameters
        ----------
        wl: str
            wavelength
        data: :class:`h5py.File`
            opened HDF5 file
        parameters: dict
            detector description
        oversampling: int
            oversampling factor
        delta_pix: float or :class:`astropy.units.Quantity`
            sub-pixel size

        Returns
        -------
        :class:`numpy.ndarray`
            PSF scaled to physical size
        """

        # load data: image and pitch of its two array axes
        ima, dx, dy = self._read_image(wl, data, parameters)

        # scale the psf image
        paos_x, paos_y = (
            np.arange(0, ima.shape[0]) * dx.to(u.um),
            np.arange(0, ima.shape[1]) * dy.to(u.um),
        )

        size = min(
            parameters["detector"]["spatial_pix"],
            parameters["detector"]["spectral_pix"],
        )
        spatial_size = size * oversampling
        spectral_size = size * oversampling

        self.debug(f"windows sizes: {spatial_size}, {spectral_size}")

        exosim_x = np.arange(0, spatial_size - 1) * delta_pix.to(u.um)
        exosim_y = np.arange(0, spectral_size - 1) * delta_pix.to(u.um)

        # align the PSF centre (PAOS array centre) with the sample that
        # downstream tasks take as the centre of the returned image, i.e.
        # ``shape // 2``. The grids have size ``spatial_size - 1``, so the
        # index ``spatial_size // 2`` would be one sample off.
        exosim_x -= exosim_x[exosim_x.size // 2] - paos_x[ima.shape[0] // 2]
        exosim_y -= exosim_y[exosim_y.size // 2] - paos_y[ima.shape[1] // 2]

        # exact flux-conserving rebinning (separable): every PAOS sample
        # is the integral over its own cell, every sub-pixel receives the
        # sum of the overlaps of the PAOS cells with it. Outside the PAOS
        # array there is no information, hence no energy.
        wx = self._overlap_matrix(
            exosim_x.to(u.um).value,
            delta_pix.to(u.um).value,
            paos_x.to(u.um).value,
            dx.to(u.um).value,
        )
        wy = self._overlap_matrix(
            exosim_y.to(u.um).value,
            delta_pix.to(u.um).value,
            paos_y.to(u.um).value,
            dy.to(u.um).value,
        )
        imac = wx @ ima @ wy.T

        return np.array(imac)

    def load_fine_psf(self, filename, parameters, sampling):
        """
        Fine-grid PSFs of the PAOS wavelengths, used to tabulate the pixel
        response function (``<psf><population>prf</population></psf>``).

        Every PAOS PSF is resampled on a grid of cells of size
        ``delta_pix / sampling`` using the same window and the same alignment
        as :meth:`load_imac` (the PAOS array centre falls on the centre sample
        ``shape // 2``). The fine cells are smaller than the PAOS cells, so the
        exact overlap rebinning of :meth:`load_imac` would be piecewise
        constant: the *shape* is the cubic (bicubic spline) interpolation of the
        PAOS intensity, with the negative values (ringing) clipped to zero, which is then rescaled such that the image sums to the exact
        energy inside the window given by the overlap rebinning (flux exact,
        shape smooth).

        Parameters
        ----------
        filename: str
            PAOS file
        parameters: dict
            channel parameters
        sampling: int
            fine samples per physical pixel

        Returns
        -------
        :class:`numpy.ndarray`
            wavelength of the PSFs in um, ascending
        :class:`numpy.ndarray`
            ``(n_wavelengths, n_spatial, n_spectral)`` cube of fine PSFs. Each
            sample is the energy in the fine cell.
        """
        delta_fine = (parameters["detector"]["delta_pix"] / sampling).to(u.um)
        with h5py.File(os.path.expanduser(filename), "r") as data:
            keys = self._psf_keys(data)
            wls = np.array([self.load_wl_sampled(k, data) for k in keys]) * u.m
            cube = [
                self._fine_imac(k, data, parameters, sampling, delta_fine) for k in keys
            ]
        wls = wls.to(u.um).value
        order = np.argsort(wls)
        return wls[order], np.array(cube)[order]

    def _fine_imac(self, wl, data, parameters, sampling, delta_fine):
        """Fine-grid PSF of one PAOS wavelength, see :meth:`load_fine_psf`."""
        ima, dx, dy = self._read_image(wl, data, parameters)

        paos_x = (np.arange(0, ima.shape[0]) * dx.to(u.um)).value
        paos_y = (np.arange(0, ima.shape[1]) * dy.to(u.um)).value
        size = min(
            parameters["detector"]["spatial_pix"],
            parameters["detector"]["spectral_pix"],
        )
        n_fine = int(size * sampling)
        h = delta_fine.value
        fine_x = np.arange(0, n_fine - 1) * h
        fine_y = np.arange(0, n_fine - 1) * h
        fine_x -= fine_x[fine_x.size // 2] - paos_x[ima.shape[0] // 2]
        fine_y -= fine_y[fine_y.size // 2] - paos_y[ima.shape[1] // 2]

        # exact energy of the window: the PAOS cell i contributes the
        # fraction of its area covered by the union of the fine cells
        def covered(paos_c, paos_size, fine_c):
            lo, hi = fine_c[0] - 0.5 * h, fine_c[-1] + 0.5 * h
            p_lo, p_hi = paos_c - 0.5 * paos_size, paos_c + 0.5 * paos_size
            return np.clip(np.minimum(hi, p_hi) - np.maximum(lo, p_lo), 0, None) / (
                paos_size
            )

        ax = covered(paos_x, dx.to(u.um).value, fine_x)
        ay = covered(paos_y, dy.to(u.um).value, fine_y)
        target = ax @ ima @ ay

        # cubic interpolation of the PAOS intensity: the bilinear one flattens
        # the peak (-0.8% for a PSF of 0.56 pixel sigma and 2.5 um PAOS cells,
        # -2.5 to -5.6% for 4.5-6.9 um cells), which the rescaling to the
        # energy of the window cannot undo
        f = RectBivariateSpline(paos_x, paos_y, ima, kx=3, ky=3)
        img = f(fine_x, fine_y)
        # no information beyond the PAOS samples: no energy there
        outside_x = (fine_x < paos_x[0]) | (fine_x > paos_x[-1])
        outside_y = (fine_y < paos_y[0]) | (fine_y > paos_y[-1])
        img[outside_x, :] = 0.0
        img[:, outside_y] = 0.0
        # the cubic spline rings (negative lobes): clipped, the energy is
        # restored by the rescaling below
        negative = img < 0.0
        positive_sum = img[~negative].sum()
        self.last_clipped_fraction = (
            float(-img[negative].sum() / positive_sum) if positive_sum > 0 else 0.0
        )
        img[negative] = 0.0
        total = img.sum()
        if total > 0:
            img *= target / total
        return img

    @staticmethod
    def _overlap_matrix(sub_centres, sub_size, paos_centres, paos_size):
        """
        Overlap matrix between two sets of equally spaced 1D cells.

        Element ``[i, j]`` is the length of the overlap between the sub-pixel
        interval ``i`` (``sub_centres[i] +- sub_size / 2``) and the PAOS cell
        ``j`` (``paos_centres[j] +- paos_size / 2``) divided by the PAOS cell
        length, i.e. the fraction of the PAOS cell that falls in the
        sub-pixel. Each row of ``W @ image`` is thus the energy collected by
        the sub-pixel, and the energy of the PAOS cells is conserved exactly.
        """
        s_lo = (sub_centres - 0.5 * sub_size)[:, None]
        s_hi = (sub_centres + 0.5 * sub_size)[:, None]
        p_lo = (paos_centres - 0.5 * paos_size)[None, :]
        p_hi = (paos_centres + 0.5 * paos_size)[None, :]
        overlap = np.clip(np.minimum(s_hi, p_hi) - np.maximum(s_lo, p_lo), 0.0, None)
        return overlap / paos_size

    def crop_image_stack(self, psf_out, ene=0.99, time_iteration=False):
        """
        It crops the image stack.
        It takes the PSF for the longest wavelength, as it is expected to be the largest PSF,
        and then selects the smallest aperture which collect at least the desired ene,
        using :func:`~exosim.utils.aperture.find_rectangular_aperture`.
        Then it removes what is outside from all the images in the psf data cube.
        The PSF stays centred on the sample ``shape // 2`` of the cropped images.

        Parameters
        ----------
        psf_out: :class:`numpy.ndarray`
            output PSF cube
        ene: float
            encircled energy desired. Default is 99%.
        time_iteration: bool
            if True, the first axis of the cube is time, and the aperture is the
            largest one found over the time steps. A cube with four axes is always
            read this way. Default is False.

        Returns
        -------
        :class:`numpy.ndarray`
            PSF cube cropped
        """

        if time_iteration or psf_out.ndim > 3:
            self.debug("looking for best aperture: iterating over time")
            images = psf_out[:, -1]
        else:
            images = psf_out[-1:]

        # the PSF is centred on the sample shape // 2 (see load_imac)
        rows, cols = images.shape[1:]
        centre = (cols // 2, rows // 2)
        sizes = [find_rectangular_aperture(ima, ene, centre)[0] for ima in images]
        h, w = np.max(sizes, axis=0)

        return psf_out[
            ..., self._centred_window(rows, h), self._centred_window(cols, w)
        ]

    @staticmethod
    def _centred_window(n, width):
        """
        Samples of an axis that contain an aperture centred on the PSF.

        The window is symmetric around the sample ``n // 2``, where the PSF is
        centred, so that the centre of the cropped axis is again its sample
        ``shape // 2``, as the tasks that use the PSF expect. It is the smallest
        one of this kind that contains the whole aperture, whose width is in
        general not an integer.

        Parameters
        ----------
        n: int
            number of samples along the axis
        width: float
            width of the aperture, in samples

        Returns
        -------
        slice
            samples to keep

        Examples
        --------
        >>> LoadPsfPaos._centred_window(61, 15.4)
        slice(22, 39, None)
        """
        centre = n // 2
        # the sample k covers from k - 0.5 to k + 0.5
        half = min(int(np.ceil(width / 2 - 0.5)), centre)
        return slice(centre - half, min(centre + half + 1, n))

    @staticmethod
    def wl_interpolate(psf_cube, wl, wl_sampled):
        """
        This function interpolates the PSF to the desired wavelength grid.
        Inside the range of the sampled wavelengths the images are linearly
        interpolated. Outside it, the image of the nearest sampled wavelength
        :math:`\\lambda_e` is used: scaled in size by :math:`\\lambda / \\lambda_e`
        conserving its energy (:func:`~exosim.utils.psf.scale_psf_image`). A linear
        extrapolation of the images is not used, as it produces negative,
        unphysical PSFs. A single sampled wavelength is the edge PSF at every other
        wavelength.

        Parameters
        ----------
        psf_cube: :class:`numpy.ndarray`
            input PSF cube
        wl: :class:`numpy.ndarray`
            desired wavelength grid
        wl_sampled: :class:`numpy.ndarray`
            input wavelength grid

        Returns
        -------
        :class:`numpy.ndarray`
            output PSF cube
        """
        # take into account different ordering
        if wl_sampled.size > 1:
            if hasattr(wl_sampled, "unit") and hasattr(wl, "unit"):
                wl = wl.to(wl_sampled.unit)
            wl_v = np.asarray(getattr(wl, "value", wl), dtype=float)
            ws_v = np.asarray(getattr(wl_sampled, "value", wl_sampled), dtype=float)
            ws_order = np.argsort(ws_v)
            ws_v = ws_v[ws_order]
            psf_cube = psf_cube[ws_order]
            lam_min, lam_max = ws_v[0], ws_v[-1]

            # avoid O(n^2) searches by using argsort + inverse index mapping
            order = np.argsort(wl_v)
            wl_sorted = wl_v[order]

            psf_cube_resh = psf_cube.reshape(
                psf_cube.shape[0], psf_cube.shape[1] * psf_cube.shape[2]
            )
            f = interp1d(
                ws_v,
                psf_cube_resh,
                axis=0,
                bounds_error=False,
                fill_value="extrapolate",
            )

            # interpolate on the sorted wavelength grid, then reorder back
            psf_out_sorted = f(wl_sorted)
            psf_out_sorted = psf_out_sorted.reshape(
                wl_sorted.size, psf_cube.shape[1], psf_cube.shape[2]
            )

            # outside the range: edge PSF, scaled (or not) in size
            for mask, edge, lam_e in (
                (wl_sorted < lam_min, 0, lam_min),
                (wl_sorted > lam_max, -1, lam_max),
            ):
                if not mask.any():
                    continue
                logger.info(
                    f"{mask.sum()} wavelengths outside the PSF range: PSFs at "
                    f"{lam_min:.4g}-{lam_max:.4g}, requested "
                    f"{wl_sorted.min():.4g}-{wl_sorted.max():.4g}; "
                    f"using the PSF at {lam_e:.4g}, scaled in size with the wavelength"
                )
                for k in np.where(mask)[0]:
                    psf_out_sorted[k] = scale_psf_image(
                        psf_cube[edge], wl_sorted[k] / lam_e
                    )
            inv_order = np.argsort(order)
            psf_out = psf_out_sorted[inv_order, ...]

        else:
            # a single PSF: it is the edge PSF at every other wavelength
            lam_e = float(
                np.asarray(getattr(wl_sampled, "value", wl_sampled)).ravel()[0]
            )
            if hasattr(wl_sampled, "unit") and hasattr(wl, "unit"):
                wl = wl.to(wl_sampled.unit)
            wl_v = np.asarray(getattr(wl, "value", wl), dtype=float)
            psf_out = np.repeat(psf_cube, wl.size, axis=0)
            if np.any(wl_v != lam_e):
                logger.info(
                    f"a single PSF at {lam_e:.4g}, scaled in size with the wavelength "
                    f"for {wl_v.min():.4g}-{wl_v.max():.4g}"
                )
            for k in np.where(wl_v != lam_e)[0]:
                psf_out[k] = scale_psf_image(psf_cube[0], wl_v[k] / lam_e)

        return psf_out
