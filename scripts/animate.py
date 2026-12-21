"""MP4 animation of a training result: soil cross-section, reference vs. PINN prediction over time.

Reads any results/*.npz written by train_solution.py or train_discovery.py, so a new sample
(--sample) or a new training seed (--seed) only requires re-running the training and pointing
this script at the new file. Nothing in here is hard-coded to a specific data set.

Panels (time runs from 0 to the final time):
    1. Reference  - cross-section of the soil, depth pointing downwards, colour = concentration u
    2. PINN       - the same for the network prediction
    3. |Error|    - absolute difference |u_PINN - u_ref|
    4. Profile    - u(x) of reference (solid) and PINN (dashed) at the current time

Requires ffmpeg (brew install ffmpeg).

Usage:
    uv run scripts/animate.py results/solution_sample0_seed1234.npz [--fps 20] [--dpi 150]
Output:
    figures/{result name}.mp4
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render off-screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent

# clean soil (dark brown) -> contaminated soil (bright yellow-green)
SOIL = LinearSegmentedColormap.from_list("soil", ["#3b2314", "#7a4a21", "#c28a3a", "#e6d84a", "#b6ff3b"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", help="results/*.npz written by train_solution.py or train_discovery.py")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=150, help="figure is 12 x 6.4 in, so dpi must give even pixel sizes")
    args = parser.parse_args()

    result = np.load(args.result)
    mode = str(result["mode"])
    x, t, u_ref, u_pred = result["x"], result["t"], result["u_ref"], result["u_pred"]  # u_*: (n_t, n_x)
    err = np.abs(u_pred - u_ref)
    rel_err_t = np.linalg.norm(u_pred - u_ref, axis=1) / np.linalg.norm(u_ref, axis=1)

    # ---- subtitle ---------------------------------------------------------------------
    if mode == "discovery":
        parts = [
            f"{n}: learned {float(result['final_' + n]):.3g} (true {float(result['true_' + n]):.3g})"
            for n in map(str, result["learn"])
        ]
        subtitle = f"Data-driven discovery, {float(result['noise']) * 100:g} % noise  |  " + ",  ".join(parts)
    else:
        subtitle = "Data-driven solution (forward problem)"
    subtitle += (
        f"  |  sample {int(result['sample'])}, seed {int(result['seed'])}, "
        f"rel. $L_2$ error {float(result['error_u']):.2e}"
    )

    # ---- figure -----------------------------------------------------------------------
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(
        2,
        4,
        width_ratios=[1, 1, 1, 2.4],
        height_ratios=[1, 0.04],
        left=0.07,
        right=0.97,
        top=0.82,
        bottom=0.12,
        wspace=0.25,
        hspace=0.35,
    )
    ax_ref, ax_pred, ax_err = (fig.add_subplot(gs[0, j]) for j in range(3))
    ax_prof = fig.add_subplot(gs[0, 3], sharey=ax_ref)

    def soil_column(ax, data, title, **kw):
        """One cross-section: a single column of cells, surface (x = 0) at the top."""
        im = ax.imshow(data[:, None], extent=[0, 1, x.max(), x.min()], aspect="auto", interpolation="nearest", **kw)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        return im

    im_ref = soil_column(ax_ref, u_ref[0], "Reference", cmap=SOIL, vmin=0, vmax=1)
    im_pred = soil_column(ax_pred, u_pred[0], "PINN prediction", cmap=SOIL, vmin=0, vmax=1)
    im_err = soil_column(ax_err, err[0], "|Error|", cmap="Reds", vmin=0, vmax=max(err.max(), 1e-3))
    ax_ref.set_ylabel("depth x [m]  (0 = surface)")
    ax_pred.tick_params(labelleft=False)
    ax_err.tick_params(labelleft=False)

    (line_ref,) = ax_prof.plot(u_ref[0], x, "b-", linewidth=2, label="Reference")
    (line_pred,) = ax_prof.plot(u_pred[0], x, "r--", linewidth=2, label="PINN")
    ax_prof.set_xlim(-0.02, 1.02)
    ax_prof.set_xlabel("concentration u")
    ax_prof.set_title("Profile", fontsize=11)
    ax_prof.tick_params(labelleft=False)
    ax_prof.legend(loc="lower right", frameon=False)
    ax_prof.grid(alpha=0.3)

    cax_u = fig.add_subplot(gs[1, 0:2])
    cax_e = fig.add_subplot(gs[1, 2])
    fig.colorbar(im_ref, cax=cax_u, orientation="horizontal", label="concentration u")
    fig.colorbar(im_err, cax=cax_e, orientation="horizontal", label="|u_PINN - u_ref|")

    fig.text(0.5, 0.965, "Contaminant seeping into the soil", ha="center", fontsize=15, weight="bold")
    fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9)
    time_text = fig.text(0.5, 0.865, "", ha="center", fontsize=13)

    def update(k: int) -> None:
        im_ref.set_data(u_ref[k][:, None])
        im_pred.set_data(u_pred[k][:, None])
        im_err.set_data(err[k][:, None])
        line_ref.set_xdata(u_ref[k])
        line_pred.set_xdata(u_pred[k])
        time_text.set_text(f"t = {t[k]:5.1f} s     rel. error at this time: {rel_err_t[k]:.2e}")

    # ---- render -----------------------------------------------------------------------
    out = ROOT / "figures" / f"{Path(args.result).stem}.mp4"
    out.parent.mkdir(exist_ok=True)
    writer = FFMpegWriter(
        fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    )
    with writer.saving(fig, str(out), dpi=args.dpi):
        for k in tqdm(range(len(t)), desc="Rendering", unit="frame"):
            update(k)
            writer.grab_frame()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
