"""Regenerate the quotient/full-filter comparison and original schematic."""

import argparse

from plot_persistent_nuisance_v2_final import render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("v2", "eps02"), default="eps02")
    render("coarse", study=parser.parse_args().study)
