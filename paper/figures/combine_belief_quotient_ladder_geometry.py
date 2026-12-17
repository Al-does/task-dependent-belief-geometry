"""Regenerate belief_quotient_ladder_probe_geometry_combined_shorter.pdf."""

import argparse
from pathlib import Path

from plot_persistent_nuisance_v2_final import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--study", choices=("v2", "eps02"), default="eps02")
    args = parser.parse_args()
    render("ladder", args.output, args.study)


if __name__ == "__main__":
    main()
