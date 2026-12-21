"""3D surface plot of an extracted diffusion-sorption sample u(t, x).

Reads data/diff_sorp_sample{INDEX}.npz (see extract_sample.py) and writes
figures/diff_sorp_sample{INDEX}_3d.png.

Usage:
    uv run scripts/plotting/plot_3d.py [--index 0] [--elev 28] [--azim 35] [--show]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent  # scripts/plotting/ -> project root


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--elev", type=float, default=28, help="camera elevation in degrees")
    p.add_argument("--azim", type=float, default=35, help="camera azimuth in degrees")
    p.add_argument("--stride", type=int, default=8, help="use every n-th grid point in x")
    p.add_argument("--show", action="store_true", help="open an interactive, rotatable window")
    args = p.parse_args()

    d = np.load(ROOT / f"data/diff_sorp_sample{args.index}.npz")
    x, t, u = d["x"][:: args.stride], d["t"], d["u"][:, :: args.stride]
    T, X = np.meshgrid(t, x, indexing="ij")  # both (n_t, n_x)

    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(T, X, u, cmap="viridis", vmin=0, vmax=1, rstride=1, cstride=1, linewidth=0, antialiased=True)
    # a few time snapshots as black lines on the surface
    for ti in (0, 10, 25, 50, 100):
        ax.plot(np.full_like(x, t[ti]), x, u[ti], color="k", lw=1)

    ax.set_xlabel("time t [s]")
    ax.set_ylabel("depth x [m]")
    ax.set_zlabel("concentration u")
    ax.set_zlim(0, 1)
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_title(f"Contaminant seeping into the soil (sample {args.index})")
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="u(t, x)")
    fig.tight_layout()

    out = ROOT / f"figures/diff_sorp_sample{args.index}_3d.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
