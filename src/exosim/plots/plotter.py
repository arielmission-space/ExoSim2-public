from exosim import __version__ as version
from exosim.plots import products


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=f"ExoSim {version}")
    parser.add_argument(
        "-i",
        "--input",
        dest="input",
        type=str,
        required=True,
        help="Input file to pass",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        type=str,
        required=True,
        default=None,
        help="Output file",
    )
    parser.add_argument(
        "-f",
        "--focal_plane",
        dest="focal",
        default=False,
        required=False,
        help="run to plot the focal plane ",
        action="store_true",
    )
    parser.add_argument(
        "-r",
        "--radiometric",
        dest="radiometric",
        default=False,
        required=False,
        help="run to plot the radiometric table",
        action="store_true",
    )
    parser.add_argument(
        "-s",
        "--subexposures",
        dest="subexposures",
        default=False,
        required=False,
        help="run to plot the sub-exposures",
        action="store_true",
    )
    parser.add_argument(
        "-n",
        "--ndrs",
        dest="ndrs",
        default=False,
        required=False,
        help="run to plot the NDRs plotter",
        action="store_true",
    )
    parser.add_argument(
        "-t",
        "--time_step",
        dest="time_step",
        type=int,
        default=0,
        required=False,
        help="focal plane time step to plot ",
    )

    parser.add_argument(
        "--plot-scale",
        dest="plot_scale",
        type=str,
        default="linear",
        required=False,
        help="plot scale. Can be 'linear' or 'dB'. Default is 'linear' ",
    )
    args = parser.parse_args()

    if args.focal:
        time = args.time_step
        products.plot_focal_plane(
            args.input,
            args.output,
            time_step=time,
            scale=args.plot_scale,
            focal_plane_name=f"focal_plane_{time}.png",
        )

    if args.radiometric:
        products.plot_radiometric(args.input, args.output)

    if args.subexposures:
        products.plot_subexposures(args.input, args.output)

    if args.ndrs:
        products.plot_ndrs(args.input, args.output)
