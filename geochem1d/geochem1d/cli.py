"""Command line: speciate a profile CSV and plot it.

    geochem1d my_profile.csv --units mmol/kgw --compare
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser(description="Speciate a 1D pore water profile with PHREEQC.")
    p.add_argument("csv", help="profile CSV. Needs depth_m and pH columns.")
    p.add_argument("--units", default="mmol/kgw", help="units of all solute columns")
    p.add_argument("--density", type=float, default=None, help="kg/L, for volume-based units")
    p.add_argument("--database", default="phreeqc.dat")
    p.add_argument("--minerals", nargs="+", default=["Calcite", "Aragonite", "Dolomite", "Gypsum"])
    p.add_argument("--depth-col", default="depth_m")
    p.add_argument("--compare", action="store_true",
                   help="also run pitzer.dat and EQ3/6 and write the comparison")
    p.add_argument("--out", default=None, help="output prefix (default: input name)")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import compare_saturation, plot_profiles, speciate_profile

    profile = pd.read_csv(a.csv, comment="#")
    prefix = a.out or os.path.splitext(a.csv)[0]
    kw = dict(units=a.units, density=a.density, depth_col=a.depth_col)
    res = speciate_profile(profile, database=a.database, minerals=a.minerals, **kw)
    res.to_csv(prefix + "_speciated.csv", index=False)
    cols = ["pH"] + [f"SI_{m}" for m in a.minerals] + ["log_pCO2"]
    plot_profiles(res, cols, depth_col=a.depth_col)
    plt.savefig(prefix + "_speciated.png", dpi=150)
    print("wrote", prefix + "_speciated.csv", "and", prefix + "_speciated.png")
    bad = res[res["charge_error_pct"].abs() > 5]
    if len(bad):
        print(f"warning: {len(bad)} sample(s) have a charge imbalance above 5%.")
    if a.compare:
        cmp = compare_saturation(profile, minerals=a.minerals, **kw)
        cmp.to_csv(prefix + "_compare.csv", index=False)
        print("wrote", prefix + "_compare.csv")
        for b, msg in cmp.attrs["failed"].items():
            print(f"backend {b} failed: {msg}")


if __name__ == "__main__":
    main()
