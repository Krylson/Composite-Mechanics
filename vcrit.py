#!/usr/bin/env python3
"""CLI: critical volume fraction of a two-phase material A + B
(parallel / iso-strain), optionally with thermal residual stress.

Example:
    python vcrit.py --RA 400 --EA 40 --RB 300 --EB 10 --VA 0.2 --save
    python vcrit.py --RA 3500 --EA 230 --RB 70 --EB 3 --aA -0.5 --aB 55 --dT -100 --VA 0.6
"""
from __future__ import annotations

import argparse

from compmech.style import FORMATS
from compmech.twophase import analyse, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Critical volume fraction of a two-phase "
                                             "material A+B (parallel / iso-strain).")
    ap.add_argument("--RA", type=float, required=True, help="ultimate strength of A (MPa)")
    ap.add_argument("--EA", type=float, required=True, help="Young's modulus of A (GPa)")
    ap.add_argument("--RB", type=float, required=True, help="ultimate strength of B (MPa)")
    ap.add_argument("--EB", type=float, required=True, help="Young's modulus of B (GPa)")
    ap.add_argument("--VA", type=float, default=0.2, help="volume fraction of A (default 0.2)")
    ap.add_argument("--aA", type=float, default=0.0, help="CTE of A (1e-6/K, default 0)")
    ap.add_argument("--aB", type=float, default=0.0, help="CTE of B (1e-6/K, default 0)")
    ap.add_argument("--dT", type=float, default=0.0,
                    help="temperature change from the stress-free (cure) state in K; "
                         "cool-down is negative, e.g. -100 (default 0)")
    ap.add_argument("--save", action="store_true", help="write the figure files")
    ap.add_argument("--prefix", default="vcrit", help="file name prefix for figures")
    ap.add_argument("--format", default="png", choices=FORMATS, help="figure file format")
    ap.add_argument("--no-show", action="store_true", help="do not open a plot window")
    args = ap.parse_args(argv)

    try:
        an = analyse(args.RA, args.EA, args.RB, args.EB,
                     a_A=args.aA * 1e-6, a_B=args.aB * 1e-6, dT=args.dT)
        print(summary(an, args.VA))
    except ValueError as e:
        ap.error(str(e))

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from compmech.plots_twophase import make_figures

    _, saved = make_figures(an, args.VA, save=args.save, prefix=args.prefix, fmt=args.format)
    for p in saved:
        print(f"saved {p}")
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
