"""

This is the script that runs the analyses. It is run from the main folder with: python -m analysis <command>

  results   Calculates the scores of the saved runs
  data      Calculates the statistics about the data, and makes the figures for it
  figures   Makes the figure with the result on Hinge

Everything is saved in out/. Settings are in config.toml, and can be changed with --set section.key=value.
"""
from __future__ import annotations

import argparse

from analysis import data_chapter, figures, results
from analysis.common import load_config


def parse_args():
    p = argparse.ArgumentParser(prog="python -m analysis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.toml")
    p.add_argument("--set", action="append", default=[], help="override, e.g. --set analysis.n_boot=1000")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("results")
    sub.add_parser("data")
    sub.add_parser("figures")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    if args.cmd == "results":
        results.main(cfg)
    elif args.cmd == "data":
        data_chapter.main(cfg)
    elif args.cmd == "figures":
        figures.main(cfg)


if __name__ == "__main__":
    main()
