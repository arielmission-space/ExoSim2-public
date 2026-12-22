from astropy.table import QTable, vstack

from exosim.log import with_logger
from exosim.tasks import radiometric
from exosim.utils.channels import channels_by_name
from exosim.utils.klass_factory import find_and_run_task


@with_logger
def create_table(payloadConfig: dict, logger=None) -> QTable:
    """
    Produces the starting radiometric table with the spectral bins and their edges.

    Each channel can name its own task with ``spectral_binning_task``. The default is
    :class:`~exosim.tasks.radiometric.estimate_spectral_binning.EstimateSpectralBinning`.

    Parameters
    ----------
    payloadConfig: dict
        payload configuration, with one or more channels under ``channel``

    Returns
    -------
    :class:`~astropy.table.QTable`
        the bins of all the channels, one channel after the other
    """

    logger.debug("Entered create_table()")

    table_list = []
    for ch, params in channels_by_name(payloadConfig["channel"]).items():
        logger.debug("Estimating spectral binning for channel %r", ch)
        estimate_spectral_binning = find_and_run_task(
            params, "spectral_binning_task", radiometric.EstimateSpectralBinning
        )
        table_list.append(estimate_spectral_binning(parameters=params))

    combined = vstack(table_list)
    logger.info(
        "Created combined radiometric table with %d rows and %d columns",
        len(combined),
        len(combined.colnames),
    )

    return combined
