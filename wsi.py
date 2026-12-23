"""Fit a tissue prior or classify whole slides from patch images."""
import argparse
from pathlib import Path

from src.wsi.tissue_prior import DEFAULT_ORDER, fit
from src.wsi.voting import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="method", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-path", required=True, help="Dataset root")
    common.add_argument("--weights", required=True, help="Trusted CoHisNet checkpoint")
    common.add_argument("--batch-size", type=int, default=8)
    common.add_argument("--num-workers", type=int, default=0)
    common.add_argument("--device", default="cuda:0")

    order = ("NEU", "SCH", "OTHER")
    prior = commands.add_parser("prior", parents=[common], help="Fit the tissue SVM on train/")
    prior.add_argument("--tissue-classes", nargs=3, default=DEFAULT_ORDER, metavar=order)
    prior.add_argument("--output", required=True, help="New joblib file")

    vote = argparse.ArgumentParser(add_help=False, parents=[common])
    vote.add_argument("--id-field", type=int, required=True, help="Zero-based slide field in stem.split('_')")
    vote.add_argument("--output", help="New JSON file")
    commands.add_parser("hard", parents=[vote], help="Hard voting on test/")

    pathvote = commands.add_parser("pathvote", parents=[vote], help="Run PathVote on test/")
    pathvote.add_argument("--svm", required=True, help="Trusted joblib from wsi.py prior")
    pathvote.add_argument("--prior-weights", help="Separate frozen tissue encoder")
    pathvote.add_argument("--tissue-classes", nargs=3, metavar=order)
    pathvote.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "configs" / "pathvote.json"),
        help="PathVote JSON configuration or saved report (default: configs/pathvote.json).",
    )

    args = parser.parse_args()
    return fit(args) if args.method == "prior" else run(args)


if __name__ == "__main__":
    main()
