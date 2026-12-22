"""channels_by_name gives the channels in one shape, whatever the payload."""

from collections import OrderedDict

import pytest

from exosim.utils.channels import channels_by_name


def test_several_channels_are_returned_as_they_are():
    channels = OrderedDict(
        [
            ("Photometer", {"value": "Photometer"}),
            ("Spectrometer", {"value": "Spectrometer"}),
        ]
    )
    assert channels_by_name(channels) is channels


def test_single_channel_is_named_by_its_value():
    description = {"value": "Photometer", "type": "photometer", "detector": {}}
    out = channels_by_name(description)
    assert list(out) == ["Photometer"]
    assert out["Photometer"] is description


def test_plain_dict_of_channels_keeps_the_order():
    channels = {"B": {"value": "B"}, "A": {"value": "A"}}
    assert list(channels_by_name(channels)) == ["B", "A"]


@pytest.mark.parametrize(
    "bad",
    [{"type": "photometer"}, {"radiometric": {"read_noise": True}}, {}, "Photometer"],
    ids=["no-value", "only-nested-sections", "empty", "text"],
)
def test_channel_without_name_raises(bad):
    with pytest.raises(ValueError, match="no 'value'"):
        channels_by_name(bad)
