"""Animation of a training result: soil cross-section, reference vs. PINN prediction over time.

Reads any results/*.npz written by train_solution.py or train_discovery.py (solution and discovery),
so a new sample (--sample) or a new training seed (--seed) only requires re-running the training and
pointing this script at the new file. Nothing in here is hard-coded to a specific data set.

Panels (time runs from 0 to the final time):
    1. Reference  - cross-section of the soil, depth pointing downwards, colour = concentration u
    2. PINN       - the same for the network prediction
    3. Error      - signed error u_PINN - u_ref (red: PINN too high, blue: PINN too low)
    4. Profile    - u(x) of reference (solid) and PINN (dashed) at the current time
    5. Error(t)   - relative L2 error of the trained PINN at each simulation time t (not training progress),
                    with a marker at the current time

The colour scale of the error panel is set by the 99th percentile of |error| over all frames
except t = 0. At t = 0 the initial value and the boundary value at the surface do not match,
so a few cells have a large error there; with the maximum as scale every later frame would be white.
Larger values are clipped (arrows on the colour bar).

Requires ffmpeg (brew install ffmpeg) for both MP4 and GIF.

Usage:
    uv run scripts/plotting/animate.py results/solution_sample0_seed1234.npz [--format both] [--fps 20] [--dpi 150]
Output:
    figures/{result name}.mp4 and/or figures/{result name}.gif
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render off-screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent  # scripts/plotting/ -> project root

# clean soil (dark brown) -> contaminated soil (bright yellow-green)
SOIL = LinearSegmentedColormap.from_list("soil", ["#3b2314", "#7a4a21", "#c28a3a", "#e6d84a", "#b6ff3b"])
INK, INK_MUTED = "#191919", "#666666"
REF_COLOR, PINN_COLOR = "#257de0", "#f47230"  # reference blue, PINN orange (colour-blind safe pair)


def subtitle_of(result) -> str:
    """One line describing the run: problem, learned parameters (discovery), sample, seed, error."""
    mode = str(result["mode"])
    if mode == "discovery":
        parts = [
            f"{n}: learned {float(result['final_' + n]):.3g} (true {float(result['true_' + n]):.3g})"
            for n in map(str, result["learn"])
        ]
        text = f"Data-driven discovery, {float(result['noise']) * 100:g} % noise  |  " + ",  ".join(parts)
    else:
        text = "Data-driven solution (forward problem)"
    return text + (
        f"  |  sample {int(result['sample'])}, seed {int(result['seed'])}, "
        f"rel. $L_2$ error {100 * float(result['error_u']):.2f} %"
    )


def make_gif(mp4: Path, gif: Path, fps: int, width: int = 900) -> None:
    """Convert the MP4 into a GIF with ffmpeg (own colour palette, so the colours stay clean)."""
    filters = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf", filters, str(gif)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", help="results/*.npz written by train_solution.py or train_discovery.py")
    parser.add_argument("--format", choices=("mp4", "gif", "both"), default="both", help="output format(s)")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=150, help="figure is 12 x 7.2 in, so dpi must give even pixel sizes")
    args = parser.parse_args()

    result = np.load(args.result)
    x, t, u_ref, u_pred = result["x"], result["t"], result["u_ref"], result["u_pred"]  # u_*: (n_t, n_x)
    error = u_pred - u_ref  # signed error
    rel_error_t = np.linalg.norm(error, axis=1) / np.linalg.norm(u_ref, axis=1)  # relative L2 error per time
    error_scale = max(float(np.percentile(np.abs(error[1:]), 99)), 1e-4)  # see module docstring

    # ---- figure layout ------------------------------------------------------------------
    # top row:    Reference | PINN | Error | Profile   (all share the same depth axis)
    # bottom row: colour bars under the soil columns  | error over time under the profile
    fig = plt.figure(figsize=(12, 7.2))
    fig.set_facecolor("white")
    gs = fig.add_gridspec(
        2, 4, width_ratios=[1, 1, 1, 2.4], height_ratios=[1, 0.3],
        left=0.07, right=0.97, top=0.81, bottom=0.08, wspace=0.34, hspace=0.32,
    )  # fmt: skip
    ax_ref = fig.add_subplot(gs[0, 0])
    ax_pred, ax_err, ax_prof = (fig.add_subplot(gs[0, j], sharey=ax_ref) for j in (1, 2, 3))
    ax_time = fig.add_subplot(gs[1, 3])

    def soil_column(ax, data, title, **kw):
        """One cross-section: a single column of cells, surface (x = 0) at the top."""
        im = ax.imshow(data[:, None], extent=[0, 1, x.max(), x.min()], aspect="auto", interpolation="nearest", **kw)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        return im

    im_ref = soil_column(ax_ref, u_ref[0], "Reference", cmap=SOIL, vmin=0, vmax=1)
    im_pred = soil_column(ax_pred, u_pred[0], "PINN prediction", cmap=SOIL, vmin=0, vmax=1)
    im_err = soil_column(ax_err, error[0], "Error  PINN $-$ reference", cmap="RdBu_r",
                         vmin=-error_scale, vmax=error_scale)  # fmt: skip
    ax_ref.set_ylabel("depth x [m]  (0 = surface)")
    ax_pred.tick_params(labelleft=False)
    ax_err.tick_params(labelleft=False)

    # profile u(x) at the current time, depth downwards like the soil columns
    (line_ref,) = ax_prof.plot(u_ref[0], x, color=REF_COLOR, linewidth=2.5, label="Reference")
    (line_pred,) = ax_prof.plot(u_pred[0], x, color=PINN_COLOR, linewidth=2, linestyle="--", label="PINN")
    ax_prof.set_xlim(-0.02, 1.02)
    ax_prof.set_ylim(x.max(), x.min())  # same depth axis as the soil columns
    ax_prof.set_xlabel("concentration u")
    ax_prof.set_title("Profile at the current time", fontsize=11)
    ax_prof.tick_params(labelleft=True)
    ax_prof.legend(loc="lower right", frameon=False)
    ax_prof.grid(alpha=0.3)

    # relative L2 error over the whole time range, the marker follows the animation
    ax_time.plot(t, rel_error_t, color=INK, linewidth=1.5)
    (time_marker,) = ax_time.plot([t[0]], [rel_error_t[0]], "o", color=PINN_COLOR, markersize=7)
    time_cursor = ax_time.axvline(t[0], color=INK_MUTED, linestyle=":", linewidth=1)
    ax_time.set_yscale("log")
    ax_time.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %"))
    ax_time.set_xlim(t[0], t[-1])
    ax_time.set_xlabel("simulation time t [s]  (not training iterations)")
    ax_time.set_title("Error of the trained PINN at each time t", fontsize=11)
    ax_time.grid(alpha=0.3)
    for ax in (ax_prof, ax_time):
        ax.spines[["top", "right"]].set_visible(False)

    # colour bars: thin strips at the top of the bottom-left cells
    holder_u, holder_e = fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2])
    for holder in (holder_u, holder_e):
        holder.axis("off")
    cax_u = holder_u.inset_axes([0, 0.78, 1, 0.14])
    cax_e = holder_e.inset_axes([0, 0.78, 1, 0.14])
    fig.colorbar(im_ref, cax=cax_u, orientation="horizontal", label="concentration u  (scale 0 … 1)")
    bar = fig.colorbar(
        im_err, cax=cax_e, orientation="horizontal", extend="both",
        label=f"PINN $-$ reference\n({1 / error_scale:.0f}x zoom vs. u)",
    )  # fmt: skip
    bar.set_ticks([-error_scale, 0, error_scale])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.2g}" if v else "0"))

    fig.text(0.5, 0.968, "Contaminant seeping into the soil", ha="center", fontsize=15, weight="bold")
    fig.text(0.5, 0.932, subtitle_of(result), ha="center", fontsize=9)
    time_text = fig.text(0.5, 0.878, "", ha="center", fontsize=13)

    def update(k: int) -> None:
        im_ref.set_data(u_ref[k][:, None])
        im_pred.set_data(u_pred[k][:, None])
        im_err.set_data(error[k][:, None])
        line_ref.set_xdata(u_ref[k])
        line_pred.set_xdata(u_pred[k])
        time_marker.set_data([t[k]], [rel_error_t[k]])
        time_cursor.set_xdata([t[k], t[k]])
        time_text.set_text(f"t = {t[k]:5.1f} s     rel. $L_2$ error at this time: {100 * rel_error_t[k]:.2f} %")

    # ---- render: MP4 first, the GIF is converted from it ----------------------------------
    out_dir = ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    mp4 = out_dir / f"{Path(args.result).stem}.mp4"
    writer = FFMpegWriter(
        fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    )
    with writer.saving(fig, str(mp4), dpi=args.dpi):
        for k in tqdm(range(len(t)), desc="Rendering", unit="frame"):
            update(k)
            writer.grab_frame()

    if args.format in ("gif", "both"):
        gif = mp4.with_suffix(".gif")
        make_gif(mp4, gif, args.fps)
        print(f"saved {gif}")
    if args.format == "gif":
        mp4.unlink()  # only needed as intermediate step
    else:
        print(f"saved {mp4}")


if __name__ == "__main__":
    main()
