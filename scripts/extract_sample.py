"""Extract one simulation from the PDEBench diffusion-sorption file and plot it.

The full HDF5 file holds 10,000 simulations (~4.2 GB). A PINN needs only one,
so this script writes a small file to work with:

    data/diff_sorp_sample{INDEX}.npz   with arrays
        x   (n_x,)        depth grid (cell centres) in (0, 1)   [m]
        t   (n_t,)        time grid in [0, 500]                 [s]
        u   (n_t, n_x)    reference concentration u(t, x)
        D, por, rho_s, k_f, n_f, sol   physical parameters
    figures/diff_sorp_sample{INDEX}.png   heatmap + snapshots

Usage:
    uv run scripts/extract_sample.py [--file data/1D_diff-sorp_NA_NA.h5] [--index 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Parameters used by PDEBench to generate the data (configs/diff-sorp.yaml).
PARAMS = dict(D=5e-4, por=0.29, rho_s=2880.0, k_f=3.5e-4, n_f=0.874, sol=1.0)


def save_sample(index: int, h5_file: str | Path = ROOT / "data/1D_diff-sorp_NA_NA.h5") -> Path:
    """Copy simulation `index` from the big HDF5 file into a small .npz and return its path.

    Also used by the training scripts (pinn_core.load_sample) to fetch a new sample on demand.
    """
    key = str(index).zfill(4)
    with h5py.File(h5_file, "r") as f:
        g = f[key]
        u = g["data"][..., 0].astype(np.float64)  # (n_t, n_x)
        x = g["grid/x"][:].astype(np.float64)
        t = g["grid/t"][:].astype(np.float64)

    out = ROOT / f"data/diff_sorp_sample{index}.npz"
    np.savez(out, x=x, t=t, u=u, **PARAMS)
    print(f"saved {out}  (u: {u.shape}, u0 = {u[0].mean():.4f})")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", default=str(ROOT / "data/1D_diff-sorp_NA_NA.h5"))
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()

    save_sample(args.index, args.file)
    d = np.load(ROOT / f"data/diff_sorp_sample{args.index}.npz")
    x, t, u = d["x"], d["t"], d["u"]

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
    im = ax0.imshow(u.T, origin="upper", aspect="auto", cmap="viridis",
                    extent=[t[0], t[-1], x[-1], x[0]], vmin=0, vmax=1)
    fig.colorbar(im, ax=ax0, label="concentration u(t, x)")
    ax0.set_xlabel("time t [s]")
    ax0.set_ylabel("depth x [m]")
    ax0.set_title(f"Reference solution, sample {args.index}")
    n = u.shape[0] - 1
    for ti in sorted({0, n // 10, n // 4, n // 2, n}):
        ax1.plot(x, u[ti], label=f"t = {t[ti]:.0f} s")
    ax1.set_xlabel("depth x [m]")
    ax1.set_ylabel("u")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Concentration profiles")
    ax1.legend()
    fig.tight_layout()
    fig_path = fig_dir / f"diff_sorp_sample{args.index}.png"
    fig.savefig(fig_path, dpi=150)
    print(f"saved {fig_path}")


if __name__ == "__main__":
    main()
