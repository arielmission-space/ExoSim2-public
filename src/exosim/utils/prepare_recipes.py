import os.path
import shutil

import exosim.tasks.load as load
from exosim.log import with_logger
from exosim.utils.run_config import RunConfig


def load_options(options_file):
    """
    It loads the configuration files into dictionaries.

    Parameters
    ----------
    options_file: str, dict, or None
        configuration data to load

    Returns
    -------
    dict:
        main configuration dictionary
    dict:
        payload configuration dictionary

    """
    if isinstance(options_file, str):
        loadOption = load.LoadOptions()
        mainConfig = loadOption(filename=options_file)
    elif isinstance(options_file, dict):
        mainConfig = options_file
    elif options_file is None:
        raise ValueError("options_file cannot be None")
    else:
        raise TypeError(f"options_file must be str or dict, got {type(options_file)}")

    payloadConfig = mainConfig["payload"]
    return mainConfig, payloadConfig


@with_logger
def copy_input_files(output_dir, logger=None):
    """
    It copied the input configuration xml file to the output folder, if they are not there already.

    Parameters
    ----------
    output_dir: str
        output folder

    """
    for fname in RunConfig.config_file_list:
        try:
            shutil.copy(fname, output_dir)
            logger.debug(f"{os.path.basename(fname)} copied in the destination folder")
        except shutil.SameFileError:
            logger.debug(f"{os.path.basename(fname)} already in the destination folder")
            continue


@with_logger
def clean_config_files(logger=None):
    """
    It clean the list of configuration files
    """
    RunConfig.config_file_list = []
    logger.debug(f"Configuration files list cleaned: {RunConfig.config_file_list}")


def start_recipe(recipe, art, options_file, output_file=None, copy_inputs=True):
    """
    The steps every recipe takes before it starts: the banner, the run settings
    in the log, the configuration and its random seed.

    It prints ``art``, logs the :class:`~exosim.utils.run_config.RunConfig`
    settings, announces the start, empties the list of configuration files, loads
    the configuration, applies its ``random_seed`` (see
    :meth:`~exosim.utils.run_config.RunConfigInit.apply_config_seed`) and, if
    ``copy_inputs`` is True and there is an output file, copies the configuration
    files next to it.

    Parameters
    ----------
    recipe: :class:`~exosim.log.Logger`
        the recipe, which gives ``graphics`` and ``announce``
    art: str
        ASCII art printed at the start
    options_file: str or dict
        configuration file, or the configuration already loaded
    output_file: str, optional
        output file of the recipe; its folder receives the configuration files
    copy_inputs: bool, optional
        whether to copy the configuration files next to the output (default True)

    Returns
    -------
    dict
        main configuration
    dict
        payload configuration

    Raises
    ------
    ValueError, TypeError
        if ``options_file`` is None or not a str or a dict (see :func:`load_options`)

    Examples
    --------
    In the ``__init__`` of a recipe:

    >>> self.mainConfig, self.payloadConfig = start_recipe(
    ...     self, astronomer1, options_file, output_file
    ... )
    """
    recipe.graphics(art)
    RunConfig.stats()
    recipe.announce("started")
    clean_config_files()
    main_config, payload_config = load_options(options_file)
    RunConfig.apply_config_seed(main_config.get("random_seed"))
    if copy_inputs and output_file is not None:
        copy_input_files(os.path.dirname(os.path.abspath(output_file)))
    return main_config, payload_config
