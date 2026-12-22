"""Channel descriptions of the payload configuration, always by name."""

from collections import OrderedDict
from collections.abc import Mapping


def channels_by_name(channels: Mapping) -> OrderedDict:
    """
    Return the channel descriptions as an ordered mapping from name to description.

    :class:`~exosim.tasks.load.load_options.LoadOptions` gives the ``channel``
    entry of the payload in two shapes: an ``OrderedDict`` from channel name to
    description when the payload has more than one channel, and the
    description itself when it has one. This function gives both the shape of
    the first, so that the code can loop over the channels in one way. The
    name of a single channel is its ``value``, which is also the name used in
    the radiometric table and in the output file.

    Parameters
    ----------
    channels: Mapping
        The ``channel`` entry of the payload configuration: a mapping from
        channel name to description, or a single description with a
        ``value`` key holding the channel name. A plain ``dict`` of channels is
        accepted too, as long as every description has its ``value``.

    Returns
    -------
    collections.OrderedDict
        Channel name to channel description, in the order of the payload.

    Raises
    ------
    ValueError
        If ``channels`` is a single description without ``value``, since the
        channel could not be matched to its rows in the tables.

    Examples
    --------
    >>> channels_by_name(
    ...     {"value": "Photometer", "type": "photometer"}
    ... )
    OrderedDict({'Photometer': {'value': 'Photometer', 'type': 'photometer'}})
    """
    if isinstance(channels, OrderedDict):
        return channels
    if isinstance(channels, Mapping):
        if "value" in channels:
            return OrderedDict([(channels["value"], channels)])
        if channels and all(
            isinstance(d, Mapping) and "value" in d for d in channels.values()
        ):
            # several channels given as a plain dict, e.g. from Python
            return OrderedDict(channels)
    raise ValueError("the channel description has no 'value' with the channel name")
