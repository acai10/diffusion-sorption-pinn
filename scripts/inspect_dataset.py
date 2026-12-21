"""Print the structure of the PDEBench 1D diffusion-sorption HDF5 file.

The file holds one group per simulation ("0000" ... "9999"), each with
    data     (n_t, n_x, 1)   concentration u(t, x)
    grid/x   (n_x,)          cell centres
    grid/t   (n_t,)          time stamps
and the simulation config as a YAML string in the group attribute "config".

Usage:
    uv run scripts/inspect_dataset.py [data/1D_diff-sorp_NA_NA.h5] [--n 200]
"""

import argparse

import h5py
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", default="data/1D_diff-sorp_NA_NA.h5")
    p.add_argument("--n", type=int, default=200, help="number of samples to summarise")
    args = p.parse_args()

    with h5py.File(args.file, "r") as f:
        keys = sorted(f.keys())
        print(f"File: {args.file}\n{len(keys)} samples, first keys: {keys[:3]}")
        g = f[keys[0]]
        for name in ("data", "grid/x", "grid/t"):
            print(f"  {keys[0]}/{name:8s} shape={g[name].shape} dtype={g[name].dtype}")
        x, t = g["grid/x"][:], g["grid/t"][:]
        print(f"x: {x.size} points in [{x.min():.5f}, {x.max():.5f}]")
        print(f"t: {t.size} points in [{t.min():.1f}, {t.max():.1f}]")
        print("config of sample 0:\n" + str(g.attrs.get("config", "n/a")))

        print(f"\nsummary of the first {args.n} samples (every {max(1, args.n // 20)}th):")
        print("  idx   u0     u(T,x=0.25)  u(T,x=0.5)  front depth at T (u > u0 + 0.05)")
        i25, i50 = np.searchsorted(x, 0.25), np.searchsorted(x, 0.5)
        for k in keys[: args.n : max(1, args.n // 20)]:
            u = f[k]["data"][..., 0]
            u0 = u[0].mean()
            above = np.flatnonzero(u[-1] > u0 + 0.05)
            depth = x[above.max()] if above.size else 0.0
            print(f"  {k}  {u0:.3f}  {u[-1, i25]:.3f}        {u[-1, i50]:.3f}       {depth:.3f}")


if __name__ == "__main__":
    main()
