import exosim.tasks.load as load
from exosim.log import Logger
from exosim.utils.channels import channels_by_name


class ExoSimTool(Logger):
    """
    *Abstract class*

    Base class for exosim tools.

    Attributes
    ----------------
    ch_param: dict
        dictionary for the channels' configurations
    options: dict
        configurations dictionary
    results: dict
        dictionary for the results output
    """

    def __init__(self, options_file: str | dict) -> None:
        super().__init__()
        if isinstance(options_file, str):
            loadOption = load.LoadOptions()
            self.options = loadOption(filename=options_file)
        elif isinstance(options_file, dict):
            self.options = options_file

        self.ch_param = dict(channels_by_name(self.options["channel"]))

        self.results = {}

    @property
    def ch_list(self) -> list[str]:
        """list of channel names"""
        return sorted(channels_by_name(self.options["channel"]))
