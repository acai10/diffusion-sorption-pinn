"""Animate the training of a finished run: the live monitor (live_plot.py) replayed as MP4 and GIF.

The curves grow from the first to the last iteration, exactly as in the live window during training:
loss terms, relative L2 error against the reference and, for discovery, the relative error of the learned parameters.
Nothing is trained here; everything is read from the result file.

The loss terms and learned parameters are always stored in the result file. The error curve is
only stored for runs trained with --live (keys monitor_iteration and monitor_error); for other
runs that panel shows a note instead.

Requires ffmpeg (brew install ffmpeg).

Usage:
    uv run scripts/plotting/plot_training.py results/discovery_sample0_seed1234_D_noise0.npz [--format both]
Output:
    figures/{result name}_training.mp4 and/or figures/{result name}_training.gif
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render off-screen
import numpy as np
from animate import make_gif
from live_plot import LivePlot, format_duration
from matplotlib.animation import FFMpegWriter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent  # scripts/plotting/ -> project root
EVERY = 100  # draw one point per 100 iterations, like the live window (Adam logs every 10, L-BFGS-B every 1)
MAX_FRAMES = 300  # the video shows at most this many frames; the curves keep all points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", help="results/*.npz written by train_solution.py or train_discovery.py")
    parser.add_argument("--format", choices=("mp4", "gif", "both"), default="both", help="output format(s)")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args()

    result = np.load(args.result)
    mode, sample, seed = str(result["mode"]), int(result["sample"]), int(result["seed"])
    learned = tuple(map(str, result["learn"])) if mode == "discovery" else ()
    true_values = {name: float(result[f"true_{name}"]) for name in learned}
    if mode == "discovery":
        title = f"Training: data-driven discovery ({'_'.join(learned)}, noise {float(result['noise']):g}), "
    else:
        title = "Training: data-driven solution, "
    title += f"sample {sample}, seed {seed}"

    # history entries (one per 10 iterations): loss terms and learned parameters
    names = [k[len("history_") :] for k in result.files if k.startswith("history_")]
    history = {name: result[f"history_{name}"] for name in names}
    values = [n for n in names if n not in ("iteration", "phase")]
    n_entries = len(history["iteration"])

    # error curve and elapsed time recorded by --live, looked up by iteration (NaN if not recorded)
    recorded, elapsed = {}, {}
    if "monitor_error" in result.files:
        recorded = dict(zip(result["monitor_iteration"].tolist(), result["monitor_error"].tolist()))
    if "monitor_elapsed" in result.files:
        elapsed = dict(zip(result["monitor_iteration"].tolist(), result["monitor_elapsed"].tolist()))
    else:  # older runs: only the total training time is known
        title += f"   |   training time {format_duration(float(result['training_time']))}"
    rows = [i for i, it in enumerate(history["iteration"]) if int(it) % EVERY == 0]
    rows = sorted(set(rows) | {n_entries - 1})  # always end at the last entry
    frame_stride = max(1, len(rows) // MAX_FRAMES)

    plot = LivePlot(None, None, learned=learned, true_values=true_values, title=title, interactive=False)
    plot.prepare_replay(error_recorded=bool(recorded))

    out_dir = ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    mp4 = out_dir / f"{Path(args.result).stem}_training.mp4"
    writer = FFMpegWriter(
        fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    )
    with writer.saving(plot.fig, str(mp4), dpi=args.dpi):
        for k, i in enumerate(tqdm(rows, desc="Rendering", unit="point")):
            iteration = int(history["iteration"][i])
            entry = {name: float(history[name][i]) for name in values}
            error = recorded.get(iteration, np.nan)
            plot.add_point(
                entry, iteration, int(history["phase"][i]), error, draw=False, elapsed=elapsed.get(iteration, np.nan)
            )
            if k % frame_stride == 0 or i == rows[-1]:
                writer.grab_frame()
        for _ in range(2 * args.fps):  # hold the final state for two seconds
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
